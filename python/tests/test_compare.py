"""bench/compare.py: the fairness rules are code, so they are tested: run order, pinning, the timing loop, the
summary statistics, the files written, and a small end-to-end comparison of both libraries."""

import csv
import importlib.metadata
import json
import pathlib
import shutil
import sys

import numpy as np
import pytest

from conftest import REPO
from vsearch_tools import write_fvecs, write_ivecs

sys.path.insert(0, str(REPO / "bench"))
import compare  # noqa: E402


def test_runs_alternate_which_library_goes_first():
    assert compare.schedule(["a", "b"], 4) == [["a", "b"], ["b", "a"], ["a", "b"], ["b", "a"]]
    three = compare.schedule(["a", "b", "c"], 3)
    assert three == [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]
    assert all(sorted(run[i] for run in three) == ["a", "b", "c"] for i in range(3))  # each library in each slot


def test_runs_are_pinned_with_taskset():
    assert compare.pinned(["python", "x.py"], 2) == ["taskset", "-c", "2", "python", "x.py"]
    assert compare.pinned(["python", "x.py"], None) == ["python", "x.py"]


def test_qps_counts_queries_over_the_whole_interval():
    now = [0.0]

    def clock():
        return now[0]

    def search():  # each pass of 100 queries takes 0.3 s on the fake clock
        now[0] += 0.3

    qps, queries, seconds = compare.measure_qps(search, 100, 1.0, clock=clock)
    assert (queries, seconds) == (400, pytest.approx(1.2))  # 4 passes: the first moment past 1 s
    assert qps == pytest.approx(400 / 1.2)


def test_summary_is_median_and_range_per_library_and_ef():
    rows = [{"library": "x", "ef": 10, "recall": 0.9, "qps": q, "build_s": b} for q, b in ((10, 1.0), (11, 3.0), (30, 2.0))]
    rows.append({"library": "y", "ef": 10, "recall": 0.8, "qps": 5, "build_s": 1.0})
    x, y = compare.summarise(rows)
    assert (x["qps_median"], x["qps_min"], x["qps_max"]) == (11, 10, 30)  # the median, not the mean (17)
    assert (x["build_s_median"], x["build_s_min"], x["build_s_max"], x["runs"]) == (2.0, 1.0, 3.0, 3)
    assert (y["library"], y["recall"], y["runs"]) == ("y", 0.8, 1)


def test_qps_at_recall_interpolates_on_the_curve_and_never_extrapolates():
    pts = [(0.90, 10000.0), (0.99, 1000.0), (0.95, 4000.0)]  # unsorted on purpose
    assert compare.qps_at_recall(pts, 0.95) == pytest.approx(4000)  # a sweep point
    assert compare.qps_at_recall(pts, 0.925) == pytest.approx((10000 * 4000) ** 0.5)  # log-midpoint
    assert compare.qps_at_recall(pts, 0.85) is None and compare.qps_at_recall(pts, 0.999) is None
    table = compare.equal_recall_table([{"library": "a", "recall": r, "qps_median": q} for r, q in pts], (0.95,))
    assert table == [(0.95, {"a": pytest.approx(4000)})]


def test_percentile_is_nearest_rank():
    values = list(range(1, 101))  # 1..100
    assert compare.percentile(values, 0.50) == 50
    assert compare.percentile(values, 0.99) == 99
    assert compare.percentile([7], 0.99) == 7
    assert compare.percentile([3, 1, 2], 0.5) == 2  # sorts first


def test_recall_warning_only_for_one_thread_builds(capsys):
    rows = [{"library": "x", "ef": 10, "recall": r, "qps": 1, "build_s": 1, "build_threads": 8} for r in (0.9, 0.91)]
    compare.summarise(rows)
    assert "WARNING" not in capsys.readouterr().err  # parallel builds differ run to run
    for r in rows:
        r["build_threads"] = 1
    compare.summarise(rows)
    assert "recall differs" in capsys.readouterr().err


def test_several_threads_are_never_pinned_to_one_cpu(tmp_path):
    config = {"dataset": "x", "libraries": ["vsearch"], "k": 10, "m": 8, "ef_construction": 64, "seed": 42,
              "efs": [10], "runs": 1, "cpu": 2, "interval_s": 0.05, "threads": 4}
    with pytest.raises(SystemExit, match="one core"):
        compare.compare(config, tmp_path)


def test_environment_records_what_the_numbers_depend_on():
    env = compare.environment()
    for key in ("cpu", "logical_cpus", "os", "kernel", "python", "compiler", "vsearch_build", "hnswlib_build",
                "git_commit", "date_utc"):
        assert env[key] not in (None, ""), key
    assert env["numpy"] == importlib.metadata.version("numpy")
    assert env["hnswlib"] == importlib.metadata.version("hnswlib")
    assert "-march=native" in env["hnswlib_build"]


def test_published_environment_holds_no_absolute_paths():
    # environment.json is committed with official results: no home folder or user name in it.
    text = json.dumps(compare.environment())
    assert str(pathlib.Path.home()) not in text and str(compare.REPO) not in text
    assert compare.shown_path(compare.REPO / ".hnswlib-nonative") == ".hnswlib-nonative"
    assert compare.shown_path(pathlib.Path.home() / "elsewhere" / "x") == "~/elsewhere/x"
    assert compare.shown_path("/opt/x/y") == "y"


@pytest.fixture
def tiny_dataset(tmp_path):
    rng = np.random.default_rng(3)
    base = rng.standard_normal((3000, 32), dtype=np.float32)
    queries = rng.standard_normal((60, 32), dtype=np.float32)
    d = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(axis=2)
    truth = np.argsort(d, axis=1, kind="stable")[:, :20].astype(np.int32)
    prefix = tmp_path / "tiny"
    write_fvecs(f"{prefix}_base.fvecs", base)
    write_fvecs(f"{prefix}_query.fvecs", queries)
    write_ivecs(f"{prefix}_groundtruth.ivecs", truth)
    return str(prefix)


def test_end_to_end_both_libraries(tmp_path, tiny_dataset):
    pytest.importorskip("hnswlib")
    config = {"dataset": tiny_dataset, "libraries": ["vsearch", "hnswlib"], "k": 10, "m": 8, "ef_construction": 64,
              "seed": 42, "efs": [10, 200], "runs": 2, "cpu": 0 if shutil.which("taskset") else None,
              "interval_s": 0.05}
    out = compare.compare(config, tmp_path / "results")
    assert json.loads((out / "config.json").read_text())["efs"] == [10, 200]
    assert json.loads((out / "environment.json").read_text())["hnswlib"]

    with open(out / "runs.csv", newline="") as f:
        runs = list(csv.DictReader(f))
    assert len(runs) == 2 * 2 * 2  # libraries x runs x efs
    firsts = [r["library"] for r in runs if r["position"] == "0" and r["ef"] == "10"]
    assert firsts == ["vsearch", "hnswlib"]  # run 1 starts with vsearch, run 2 with hnswlib
    for r in runs:
        assert float(r["seconds"]) >= 0.05 and int(r["queries"]) % 60 == 0 and float(r["qps"]) > 0
        assert r["threads"] == "1", f"{r['library']} ran with {r['threads']} threads"

    with open(out / "summary.csv", newline="") as f:
        summary = {(r["library"], int(r["ef"])): r for r in csv.DictReader(f)}
    for library in ("vsearch", "hnswlib"):
        low, high = float(summary[library, 10]["recall"]), float(summary[library, 200]["recall"])
        assert high >= 0.99, f"{library}: recall {high} at ef 200 (is ef reaching the search?)"
        assert high > low, f"{library}: ef 10 and ef 200 give the same recall {low}"
        assert int(summary[library, 10]["runs"]) == 2


def test_a_build_is_never_timed_under_the_other_name(tmp_path, tiny_dataset, monkeypatch):
    hnswlib = pytest.importorskip("hnswlib")
    import pathlib

    config = {"dataset": tiny_dataset, "k": 10, "m": 8, "ef_construction": 32, "seed": 42, "efs": [10],
              "interval_s": 0.01}
    # "hnswlib-nonative" asked for, but its folder has no build: hnswlib comes from the venv -> refuse.
    monkeypatch.setattr(compare, "NONATIVE_DIR", tmp_path / "empty")
    with pytest.raises(RuntimeError, match="hnswlib-nonative"):
        compare.worker("hnswlib-nonative", config)
    # "hnswlib" asked for, but the module in use sits in the no-native folder -> refuse.
    monkeypatch.setattr(compare, "NONATIVE_DIR", pathlib.Path(hnswlib.__file__).parent)
    with pytest.raises(RuntimeError, match="hnswlib: hnswlib was loaded from"):
        compare.worker("hnswlib", config)


def test_comparing_hnswlib_nonative_needs_its_build(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "NONATIVE_DIR", tmp_path / "missing")
    with pytest.raises(SystemExit, match="install_hnswlib_nonative.sh"):
        compare.compare({"dataset": "x", "libraries": ["vsearch", "hnswlib-nonative"]}, tmp_path / "out")
