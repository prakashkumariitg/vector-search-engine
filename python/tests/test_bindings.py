"""The Python module against the C++ index (exactly), against numpy (distances), and with hostile inputs."""

import numpy as np
import pytest

import vsearch

DIM, N, NQ = 16, 2000, 50


@pytest.fixture
def data():
    rng = np.random.default_rng(7)
    return rng.standard_normal((N, DIM), dtype=np.float32), rng.standard_normal((NQ, DIM), dtype=np.float32)


def build(base, metric="l2", ids=None, **kw):
    index = vsearch.Index(DIM, metric=metric, m=8, ef_construction=64, seed=3, **kw)
    index.add(np.arange(len(base)) if ids is None else ids, base)
    return index


# --- same answers as the C++ index ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_equals_cpp_index_exactly(data, reference, metric):
    base, queries = data
    ids, dist = build(base, metric).search(queries, k=10, ef=30)
    ref_ids, ref_dist = reference(base, queries, metric, 8, 64, 3, 10, 30)
    np.testing.assert_array_equal(ids, ref_ids)
    np.testing.assert_array_equal(dist, ref_dist)  # bit-for-bit: same code, same input


def test_user_ids_map_through(data, reference):
    base, queries = data
    user_ids = (np.arange(N, dtype=np.int64) * 1_000_003 + 2**62) % (2**63 - 1)  # large, scattered, unique
    ids, _ = build(base, ids=user_ids).search(queries, k=10, ef=30)
    ref_ids, _ = reference(base, queries, "l2", 8, 64, 3, 10, 30)
    np.testing.assert_array_equal(ids, user_ids[ref_ids])


def test_batches_change_nothing(data):
    base, queries = data
    one = build(base)
    three = vsearch.Index(DIM, m=8, ef_construction=64, seed=3)
    for part in np.array_split(np.arange(N), 3):
        three.add(part, base[part])
    a_ids, a_dist = one.search(queries, k=10, ef=30)
    b_ids, b_dist = three.search(queries, k=10, ef=30)
    np.testing.assert_array_equal(a_ids, b_ids)
    np.testing.assert_array_equal(a_dist, b_dist)
    for q in (0, 17, NQ - 1):  # one query at a time gives the same row
        ids, dist = one.search(queries[q : q + 1], k=10, ef=30)
        np.testing.assert_array_equal(ids[0], a_ids[q])
        np.testing.assert_array_equal(dist[0], a_dist[q])


# --- results make sense on their own -------------------------------------------------------------------------


def test_shapes_types_order_and_distances(data):
    base, queries = data
    ids, dist = build(base).search(queries, k=10, ef=30)
    assert ids.shape == dist.shape == (NQ, 10)
    assert ids.dtype == np.int64 and dist.dtype == np.float32
    assert np.all(np.diff(dist, axis=1) >= 0)  # closest first
    exact = ((queries[:, None, :] - base[ids]) ** 2).sum(-1)  # squared L2 recomputed by numpy
    np.testing.assert_allclose(dist, exact, rtol=1e-4, atol=1e-4)


def test_recall_against_brute_force(data):
    base, queries = data
    ids, _ = build(base).search(queries, k=10, ef=100)
    truth = np.argsort(((queries[:, None, :] - base[None, :, :]) ** 2).sum(-1), axis=1)[:, :10]
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(ids, truth)])
    assert recall >= 0.95, recall


def test_fewer_vectors_than_k_are_padded():
    index = vsearch.Index(4)
    index.add(np.array([5, 9, 2]), np.eye(4, dtype=np.float32)[:3])
    ids, dist = index.search(np.zeros((2, 4), dtype=np.float32), k=5)
    assert sorted(ids[0, :3]) == [2, 5, 9]
    np.testing.assert_array_equal(ids[:, 3:], -1)
    assert np.all(np.isinf(dist[:, 3:])) and np.all(np.isfinite(dist[:, :3]))


def test_properties_and_repr():
    index = vsearch.Index(8, metric="cosine", m=12, ef_construction=50)
    assert (index.dim, index.metric, index.m, index.ef_construction, len(index)) == (8, "cosine", 12, 50, 0)
    assert repr(index) == "vsearch.Index(dim=8, metric='cosine', m=12, ef_construction=50, size=0)"
    ids, dist = index.search(np.ones((1, 8), dtype=np.float32), k=3)  # empty index: all padding
    np.testing.assert_array_equal(ids, -1)


# --- hostile inputs: ValueError, and the index is unchanged -------------------------------------------------


GOOD = np.ones((3, DIM), dtype=np.float32)


@pytest.mark.parametrize(
    "vectors, message",
    [
        (np.ones((3, DIM)), "float32"),  # numpy's default float64
        (np.ones((3, DIM), dtype=np.int32), "float32"),
        (np.ones(DIM, dtype=np.float32), "2-D"),  # one vector without reshape
        (np.ones((3, DIM, 1), dtype=np.float32), "2-D"),
        (np.ones((3, DIM + 1), dtype=np.float32), "columns"),
        (np.ones((3, 2 * DIM), dtype=np.float32)[:, ::2], "C-contiguous"),  # strided view
    ],
)
def test_bad_vectors_rejected(vectors, message):
    index = vsearch.Index(DIM)
    with pytest.raises(ValueError, match=message):
        index.add(np.arange(len(vectors)), vectors)
    assert len(index) == 0


def test_fortran_order_rejected():
    vectors = np.asfortranarray(np.ones((3, DIM), dtype=np.float32))
    assert not vectors.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        vsearch.Index(DIM).add(np.arange(3), vectors)


@pytest.mark.parametrize(
    "ids, message",
    [
        (np.array([0.0, 1.0, 2.0]), "integers"),
        (np.array([0, 1]), "one id per vector"),
        (np.array([[0, 1, 2]]), "one id per vector"),
        (np.array([0, -1, 2]), ">= 0"),
        (np.array([0, 2**63, 1], dtype=np.uint64), "below 2\\^63"),
        (np.array([4, 7, 4]), "appears twice"),
    ],
)
def test_bad_ids_rejected(ids, message):
    index = vsearch.Index(DIM)
    with pytest.raises(ValueError, match=message):
        index.add(ids, GOOD)
    assert len(index) == 0


def test_bad_batch_leaves_index_unchanged():
    index = vsearch.Index(DIM)
    index.add(np.array([1, 2, 3]), GOOD)
    bad_value = GOOD.copy()
    bad_value[2, 5] = np.nan
    with pytest.raises(ValueError, match="row 2 has a NaN"):
        index.add(np.array([10, 11, 12]), bad_value)
    with pytest.raises(ValueError, match="id 3 is already in the index"):
        index.add(np.array([20, 21, 3]), GOOD)
    zero = GOOD.copy()
    zero[1] = 0
    cosine = vsearch.Index(DIM, metric="cosine")
    with pytest.raises(ValueError, match="row 1 is all zeros"):
        cosine.add(np.arange(3), zero)
    assert len(index) == 3 and len(cosine) == 0


def test_bad_queries_and_arguments():
    index = vsearch.Index(DIM)
    index.add(np.arange(3), GOOD)
    with pytest.raises(ValueError, match="float32"):
        index.search(np.ones((1, DIM)), k=1)
    with pytest.raises(ValueError, match="columns"):
        index.search(np.ones((1, DIM - 1), dtype=np.float32), k=1)
    with pytest.raises(ValueError, match="k must be at least 1"):
        index.search(np.ones((1, DIM), dtype=np.float32), k=0)
    with pytest.raises(ValueError, match="metric"):
        vsearch.Index(DIM, metric="euclid")
    with pytest.raises(ValueError):  # C++ std::invalid_argument (m < 2) arrives as ValueError
        vsearch.Index(DIM, m=1)
