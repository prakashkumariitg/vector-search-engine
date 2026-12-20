"""num_threads on add and search (ADR 0024, 0025): the C++ batch APIs through Python."""

import numpy as np
import pytest

import vsearch

DIM, N, NQ = 16, 3000, 200


@pytest.fixture
def data():
    rng = np.random.default_rng(11)
    return rng.standard_normal((N, DIM), dtype=np.float32), rng.standard_normal((NQ, DIM), dtype=np.float32)


def fresh():
    return vsearch.Index(DIM, metric="l2", m=8, ef_construction=64, seed=5)


def exact_top10(base, queries):
    d = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(axis=2)
    return np.argsort(d, axis=1, kind="stable")[:, :10]


def recall(found, truth):
    return np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth)])


@pytest.mark.parametrize("threads", [2, 4, 0])
def test_search_on_threads_gives_identical_answers(data, threads):
    base, queries = data
    index = fresh()
    index.add(np.arange(N), base)
    ids1, dist1 = index.search(queries, k=10, ef=40)
    ids_t, dist_t = index.search(queries, k=10, ef=40, num_threads=threads)
    np.testing.assert_array_equal(ids_t, ids1)
    np.testing.assert_array_equal(dist_t, dist1)


def test_parallel_add_gives_a_good_index_that_saves_and_loads(data, tmp_path):
    base, queries = data
    serial, parallel = fresh(), fresh()
    serial.add(np.arange(N), base)
    parallel.add(np.arange(N), base, num_threads=8)
    assert len(parallel) == N
    truth = exact_top10(base, queries)
    r_serial = recall(serial.search(queries, k=10, ef=64)[0], truth)
    r_parallel = recall(parallel.search(queries, k=10, ef=64)[0], truth)
    assert r_parallel > 0.9, r_parallel  # random 16-d data at ef 64: ~0.97 either way
    assert abs(r_parallel - r_serial) < 0.03, (r_serial, r_parallel)
    parallel.save(tmp_path / "p.vsidx")
    loaded = vsearch.Index.load(tmp_path / "p.vsidx")
    np.testing.assert_array_equal(loaded.search(queries, k=10)[0], parallel.search(queries, k=10)[0])


def test_parallel_add_continues_an_index_and_checks_the_batch_first(data):
    base, _ = data
    index = fresh()
    index.add(np.arange(1000), base[:1000], num_threads=4)
    before = index.search(base[:20], k=5)[0]
    with pytest.raises(ValueError, match="already in the index"):
        index.add(np.arange(900, 1900), base[900:1900], num_threads=4)  # ids 900-999 exist
    with pytest.raises(ValueError):
        index.add(np.array([1000] * 1000), base[1000:2000], num_threads=4)  # an id twice in the batch
    assert len(index) == 1000
    np.testing.assert_array_equal(index.search(base[:20], k=5)[0], before)
    index.add(np.arange(1000, N), base[1000:], num_threads=0)
    assert len(index) == N


def test_num_threads_is_keyword_only(data):
    base, queries = data
    index = fresh()
    with pytest.raises(TypeError):
        index.add(np.arange(N), base, 4)
    index.add(np.arange(N), base)
    with pytest.raises(TypeError):
        index.search(queries, 10, 40, 4)
