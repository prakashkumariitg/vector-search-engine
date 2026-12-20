"""Parity: one engine, two front ends. Python and C++ must agree at three strengths: the same recall, the same
answers per query, the same bytes on disk. Also save / load from Python, and the numpy fvecs / recall helpers."""

import pathlib
import re
import subprocess

import numpy as np
import pytest

import vsearch
from conftest import BUILD_DIR, DATA_DIR
from vsearch_tools import read_fvecs, read_ivecs, recall_at_k, write_fvecs, write_ivecs

DIM = 24
METRICS = ["l2", "ip", "cosine"]


def random(n, seed, dim=DIM):
    return np.random.default_rng(seed).standard_normal((n, dim), dtype=np.float32)


def build(metric="l2", n=1500, data_seed=1, **params):  # params go to Index (m, ef_construction, seed)
    base = random(n, data_seed)
    index = vsearch.Index(DIM, metric=metric, **params)
    index.add(np.arange(n), base)
    return index, base


# --- save / load ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_save_load_round_trip(tmp_path, metric):
    index, _ = build(metric, m=10, ef_construction=80, seed=7)
    index.save(tmp_path / "a.vsh")
    loaded = vsearch.Index.load(tmp_path / "a.vsh")
    assert (len(loaded), loaded.dim, loaded.metric, loaded.m, loaded.ef_construction, loaded.seed) == (
        len(index), DIM, metric, 10, 80, 7)
    queries = random(200, 2)
    for got, want in zip(loaded.search(queries, k=10, ef=50), index.search(queries, k=10, ef=50)):
        np.testing.assert_array_equal(got, want)
    loaded.save(tmp_path / "b.vsh")  # saving what was loaded gives the same bytes
    assert (tmp_path / "a.vsh").read_bytes() == (tmp_path / "b.vsh").read_bytes()


def test_save_and_load_take_str_and_pathlib(tmp_path):
    index, _ = build(n=100)
    index.save(str(tmp_path / "s.vsh"))
    index.save(pathlib.Path(tmp_path) / "p.vsh")
    assert len(vsearch.Index.load(str(tmp_path / "p.vsh"))) == len(vsearch.Index.load(tmp_path / "s.vsh")) == 100


def test_a_loaded_index_keeps_adding_as_the_original(tmp_path):
    # The file stores how many random levels were drawn, so a loaded index continues the same level stream.
    more = random(500, 3)
    original, _ = build(n=1000)
    original.save(tmp_path / "x.vsh")
    loaded = vsearch.Index.load(tmp_path / "x.vsh")
    for index in (original, loaded):
        index.add(np.arange(1000, 1500), more)
    original.save(tmp_path / "o.vsh")
    loaded.save(tmp_path / "l.vsh")
    assert (tmp_path / "o.vsh").read_bytes() == (tmp_path / "l.vsh").read_bytes()


def test_load_a_missing_file_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        vsearch.Index.load(tmp_path / "nope.vsh")


def test_save_to_a_missing_folder_raises_oserror(tmp_path):
    index, _ = build(n=50)
    with pytest.raises(OSError):
        index.save(tmp_path / "no" / "such" / "folder" / "x.vsh")


@pytest.mark.parametrize("damage", ["truncated", "flipped byte", "not an index", "empty"])
def test_a_bad_file_raises_formaterror(tmp_path, damage):
    index, _ = build(n=200)
    index.save(tmp_path / "good.vsh")
    data = bytearray((tmp_path / "good.vsh").read_bytes())
    if damage == "truncated":
        data = data[: len(data) // 2]
    elif damage == "flipped byte":
        data[len(data) // 2] ^= 0x01
    elif damage == "not an index":
        data = bytearray(b"hello, this is a text file, not an index\n" * 10)
    else:
        data = bytearray()
    (tmp_path / "bad.vsh").write_bytes(bytes(data))
    with pytest.raises(vsearch.FormatError):
        vsearch.Index.load(tmp_path / "bad.vsh")


def test_formaterror_is_a_valueerror():
    assert issubclass(vsearch.FormatError, ValueError)


def test_save_keeps_the_old_file_if_writing_fails(tmp_path):
    index, _ = build(n=100)
    target = tmp_path / "keep.vsh"
    index.save(target)
    before = target.read_bytes()
    (tmp_path / "keep.vsh.tmp").mkdir()  # save writes path.tmp first; a folder in the way makes that fail
    bigger, _ = build(n=300)
    with pytest.raises(OSError):
        bigger.save(target)
    assert target.read_bytes() == before


# --- Python and C++ give the same bytes -------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_python_and_cpp_save_identical_files(tmp_path, reference, metric):
    base, queries = random(2000, 4), random(50, 5)
    ref_ids, ref_dist = reference(base, queries, metric, 12, 100, 9, 10, 40, save=tmp_path / "cpp.vsh")
    index = vsearch.Index(DIM, metric=metric, m=12, ef_construction=100, seed=9)
    index.add(np.arange(len(base)), base)
    index.save(tmp_path / "py.vsh")
    assert (tmp_path / "py.vsh").read_bytes() == (tmp_path / "cpp.vsh").read_bytes()
    # and the C++ file, loaded in Python, answers as the C++ index did
    ids, dist = vsearch.Index.load(tmp_path / "cpp.vsh").search(queries, k=10, ef=40)
    np.testing.assert_array_equal(ids, ref_ids)
    np.testing.assert_array_equal(dist, ref_dist)


# --- the numpy helpers ------------------------------------------------------------------------------------------


def test_fvecs_and_ivecs_round_trip(tmp_path):
    x = random(37, 6, dim=5)
    t = np.arange(37 * 4, dtype=np.int32).reshape(37, 4)
    write_fvecs(tmp_path / "x.fvecs", x)
    write_ivecs(tmp_path / "t.ivecs", t)
    rx, rt = read_fvecs(tmp_path / "x.fvecs"), read_ivecs(tmp_path / "t.ivecs")
    np.testing.assert_array_equal(rx, x)
    np.testing.assert_array_equal(rt, t)
    assert rx.dtype == np.float32 and rt.dtype == np.int32
    assert rx.flags.c_contiguous and rt.flags.c_contiguous  # so Index.add / search take them without a copy


def test_read_fvecs_rejects_malformed_files(tmp_path):
    write_fvecs(tmp_path / "x.fvecs", random(10, 7, dim=4))
    data = (tmp_path / "x.fvecs").read_bytes()
    (tmp_path / "short.fvecs").write_bytes(data[:-4])  # last row cut
    with pytest.raises(ValueError, match="whole number of rows"):
        read_fvecs(tmp_path / "short.fvecs")
    mixed = bytearray(data)
    mixed[5 * 20 : 5 * 20 + 4] = np.int32(3).tobytes()  # row 5 claims dimension 3
    (tmp_path / "mixed.fvecs").write_bytes(bytes(mixed))
    with pytest.raises(ValueError, match="row 5 has dimension 3"):
        read_fvecs(tmp_path / "mixed.fvecs")
    (tmp_path / "empty.fvecs").write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        read_fvecs(tmp_path / "empty.fvecs")


def test_recall_at_k():
    truth = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    assert recall_at_k([[1, 2], [5, 6]], truth, 2) == 1.0
    assert recall_at_k([[2, 1], [6, 9]], truth, 2) == 0.75  # order inside the top k doesn't matter
    assert recall_at_k([[1, 1], [5, 5]], truth, 2) == 0.5  # a repeated id counts once
    assert recall_at_k([[1, -1], [-1, -1]], truth, 2) == 0.25  # padding is a miss
    assert recall_at_k([[3, 1, 2], [9, 9, 9]], truth, 2) == 0.25  # only the first k found count
    assert recall_at_k([[1], [5]], truth, 2) == 0.5  # fewer than k found: the rest are misses
    with pytest.raises(ValueError):
        recall_at_k([[1, 2]], truth, 2)  # one row for two queries
    with pytest.raises(ValueError):
        recall_at_k([[1, 2], [5, 6]], truth, 5)  # k beyond truth's width


# --- SIFT-small: Python equals the C++ bench --------------------------------------------------------------------

SIFT = DATA_DIR / "siftsmall" / "siftsmall"
EFS = [10, 20, 40]


@pytest.fixture(scope="module")
def sift():
    if not pathlib.Path(f"{SIFT}_base.fvecs").exists():
        pytest.skip("SIFT-small not downloaded (scripts/download_siftsmall.sh)")
    return read_fvecs(f"{SIFT}_base.fvecs"), read_fvecs(f"{SIFT}_query.fvecs"), read_ivecs(f"{SIFT}_groundtruth.ivecs")


@pytest.fixture(scope="module")
def sift_index(sift):
    base, _, _ = sift
    index = vsearch.Index(base.shape[1], metric="l2", m=16, ef_construction=200, seed=42)  # the bench's defaults
    index.add(np.arange(len(base)), base)
    return index


def bench(*args):
    """Runs vsearch_bench and returns {efSearch: recall@10} from its table."""
    tool = BUILD_DIR / "vsearch_bench"
    out = subprocess.run([str(tool), "--data", str(SIFT), "--index", "hnsw", "--m", "16", "--efc", "200", "--ef",
                          ",".join(map(str, EFS)), "--k", "10", "--repeats", "1", *map(str, args)],
                         check=True, capture_output=True, text=True).stdout
    table = out.split("efSearch", 1)[1].split("\n\n", 1)[0]  # the table ends at the first blank line
    rows = re.findall(r"^\s*(\d+)\s+([0-9.]+)\s", table, flags=re.M)
    return {int(ef): float(recall) for ef, recall in rows}, out


def test_recall_equals_the_cpp_bench_and_files_are_identical(sift, sift_index, tmp_path):
    _, queries, truth = sift
    cpp, out = bench("--save-index", tmp_path / "cpp.vsh")
    assert "all 8 rules hold" in out
    assert sorted(cpp) == EFS
    for ef in EFS:
        ids, _ = sift_index.search(queries, k=10, ef=ef)
        # The bench prints 4 decimals; the C++ value is a mean of per-query hits / 10, as here.
        assert round(recall_at_k(ids, truth, 10), 4) == cpp[ef], f"ef {ef}"
    sift_index.save(tmp_path / "py.vsh")
    assert (tmp_path / "py.vsh").read_bytes() == (tmp_path / "cpp.vsh").read_bytes()


@pytest.mark.parametrize("ef", EFS)
def test_answers_equal_the_cpp_index_per_query(sift, sift_index, reference, ef):
    base, queries, _ = sift
    ref_ids, ref_dist = reference(base, queries, "l2", 16, 200, 42, 10, ef)
    ids, dist = sift_index.search(queries, k=10, ef=ef)
    np.testing.assert_array_equal(ids, ref_ids)
    np.testing.assert_array_equal(dist, ref_dist)


def test_a_python_saved_file_loads_in_the_cpp_bench(sift, sift_index, tmp_path):
    _, queries, truth = sift
    sift_index.save(tmp_path / "py.vsh")
    cpp, out = bench("--load-index", tmp_path / "py.vsh")
    assert "loaded" in out and "all 8 rules hold" in out
    for ef in EFS:
        ids, _ = sift_index.search(queries, k=10, ef=ef)
        assert round(recall_at_k(ids, truth, 10), 4) == cpp[ef], f"ef {ef}"
