"""Zero-copy input, numpy-owned results, the GIL released during add / search, and the lock that replaces it."""

import gc
import threading
import time

import numpy as np
import pytest

import vsearch

DIM = 32


def random(n, seed):
    return np.random.default_rng(seed).standard_normal((n, DIM), dtype=np.float32)


@pytest.fixture(scope="module")
def built():
    base = random(5000, 1)
    index = vsearch.Index(DIM, m=12, ef_construction=100, seed=5)
    index.add(np.arange(len(base)), base)
    return index, base


# --- zero-copy --------------------------------------------------------------------------------------------------


def test_add_reads_the_numpy_buffer_in_place():
    base = random(300, 2)
    index = vsearch.Index(DIM)
    index.add(np.arange(100), base[:100])
    assert index._last_input_address == base.ctypes.data
    rows = base[100:300]  # a C-contiguous view into the middle of base: still no copy
    assert rows.flags.c_contiguous and not rows.flags.owndata
    index.add(np.arange(100, 300), rows)
    assert index._last_input_address == rows.ctypes.data == base.ctypes.data + 100 * DIM * 4


def test_search_reads_the_numpy_buffer_in_place(built):
    index, _ = built
    queries = random(20, 3)
    index.search(queries, k=5)
    assert index._last_input_address == queries.ctypes.data


def test_cosine_also_reads_in_place():  # it normalises one row at a time into scratch, not the whole array
    base = random(50, 4)
    index = vsearch.Index(DIM, metric="cosine")
    index.add(np.arange(50), base)
    assert index._last_input_address == base.ctypes.data


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.int32, np.uint32, np.uint64, np.int64])
def test_ids_of_any_integer_type(dtype):  # non-int64 ids are converted: the converted copy must outlive its use
    n = 127 if np.dtype(dtype).itemsize == 1 else 200  # int8 holds 0..127
    base, ids = random(n, 6), np.arange(n).astype(dtype)
    index = vsearch.Index(DIM)
    index.add(ids, base)
    found, _ = index.search(base, k=1, ef=50)
    np.testing.assert_array_equal(found[:, 0], ids.astype(np.int64))  # each vector finds itself, under its own id


def test_ids_from_a_python_list():
    index = vsearch.Index(DIM)
    index.add([7, 3, 11], random(3, 7))
    assert len(index) == 3


# --- result ownership ------------------------------------------------------------------------------------------


def test_results_are_new_numpy_owned_arrays(built):
    index, _ = built
    queries = random(10, 8)
    ids, dist = index.search(queries, k=5)
    for a in (ids, dist):
        assert a.flags.owndata and a.base is None and a.flags.writeable and a.flags.c_contiguous
    ids2, _ = index.search(queries, k=5)
    assert ids2.ctypes.data != ids.ctypes.data  # each call allocates its own


def test_results_outlive_the_index():
    base = random(500, 9)
    index = vsearch.Index(DIM)
    index.add(np.arange(500), base)
    ids, dist = index.search(base[:10], k=3)
    expected = ids.copy(), dist.copy()
    del index
    gc.collect()
    _ = [np.ones(10_000) for _ in range(50)]  # churn the allocator: freed memory would be reused
    np.testing.assert_array_equal(ids, expected[0])
    np.testing.assert_array_equal(dist, expected[1])


# --- the GIL is released -----------------------------------------------------------------------------------------


def longest_main_thread_pause(work):
    """Runs work() in a thread; the main thread spins and records its longest pause. Returns (pause, work time)."""
    done = threading.Event()
    took = {}

    def run():
        start = time.perf_counter()
        work()
        took["s"] = time.perf_counter() - start
        done.set()

    worker = threading.Thread(target=run)
    # The clock starts before start(): start() waits for the new thread, and a worker that holds the GIL can run
    # the whole call before start() returns. Timed from after start(), the loop below would never run, the pause
    # would read 0 and a GIL-holding search would pass (it did: found by a planted bug in session 3).
    last = time.perf_counter()
    longest = 0.0
    worker.start()
    while not done.is_set():
        now = time.perf_counter()
        longest = max(longest, now - last)
        last = now
    longest = max(longest, time.perf_counter() - last)  # counts a freeze that ends the loop, too
    worker.join()
    return longest, took["s"]


def test_search_releases_the_gil(built):
    index, _ = built
    queries = random(20_000, 10)
    pause, took = longest_main_thread_pause(lambda: index.search(queries, k=10, ef=200))
    assert took > 0.2, f"search took only {took:.3f} s: too short to tell"
    # Holding the GIL, the main thread would be frozen for the whole search (pause ~ took).
    assert pause < 0.25 * took, f"main thread paused {pause:.3f} s during a {took:.3f} s search"


def test_add_releases_the_gil():
    base = random(8000, 11)
    index = vsearch.Index(DIM, m=12, ef_construction=200)
    pause, took = longest_main_thread_pause(lambda: index.add(np.arange(len(base)), base))
    assert took > 0.2, f"add took only {took:.3f} s: too short to tell"
    assert pause < 0.25 * took, f"main thread paused {pause:.3f} s during a {took:.3f} s add"


# --- the lock that replaces the GIL ------------------------------------------------------------------------------


def test_concurrent_searches_match_one_thread(built):
    index, _ = built
    queries = random(4000, 12)
    expected_ids, expected_dist = index.search(queries, k=10, ef=60)
    parts = np.array_split(np.arange(len(queries)), 4)
    out = [None] * 4

    def run(i):
        out[i] = index.search(queries[parts[i]], k=10, ef=60)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    np.testing.assert_array_equal(np.concatenate([o[0] for o in out]), expected_ids)
    np.testing.assert_array_equal(np.concatenate([o[1] for o in out]), expected_dist)


def test_adds_during_searches_build_the_same_graph():
    base = random(6000, 13)
    queries = random(200, 14)
    sequential = vsearch.Index(DIM, m=12, ef_construction=100, seed=9)
    start_time = time.perf_counter()
    sequential.add(np.arange(len(base)), base)
    alone = time.perf_counter() - start_time

    index = vsearch.Index(DIM, m=12, ef_construction=100, seed=9)
    index.add(np.arange(1000), base[:1000])
    stop = threading.Event()
    errors = []

    def searcher():
        while not stop.is_set():
            ids, _ = index.search(queries, k=10, ef=40)
            if not ((ids >= 0) & (ids < len(base))).all():
                errors.append("an id that was never added")

    searchers = [threading.Thread(target=searcher) for _ in range(3)]
    for t in searchers:
        t.start()
    start_time = time.perf_counter()
    for start in range(1000, len(base), 500):  # one writer, same order as the sequential build
        index.add(np.arange(start, start + 500), base[start : start + 500])
    with_searchers = time.perf_counter() - start_time
    stop.set()
    for t in searchers:
        t.join()
    assert not errors
    assert len(index) == len(base)
    # Writer starvation: without the turnstile the adds waited 189 s here (1 s alone). Searches may slow them
    # down, but only by the time each batch waits for running searches to finish.
    assert with_searchers < 10 * alone + 2.0, f"adds took {with_searchers:.1f} s with searchers, {alone:.1f} s alone"
    # Same rows, same order, same seed: the graph must be the one built without any concurrent searches.
    a = index.search(queries, k=10, ef=40)
    b = sequential.search(queries, k=10, ef=40)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_racing_duplicate_adds_never_half_apply():
    vectors = random(2001, 15)
    for _ in range(30):
        index = vsearch.Index(DIM, m=8, ef_construction=40)
        first = (np.arange(1000), vectors[:1000])
        second = (np.append(np.arange(1000, 2000), 0), vectors[1000:2001])  # id 0 clashes with the first batch
        gate = threading.Barrier(2)
        failures = []

        def add(batch):
            gate.wait()
            try:
                index.add(*batch)
            except ValueError:
                failures.append(1)

        threads = [threading.Thread(target=add, args=(b,)) for b in (first, second)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(failures) == 1
        assert len(index) in (1000, 1001)  # one whole batch, never part of the other
