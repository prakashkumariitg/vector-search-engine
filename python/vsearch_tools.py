"""Helpers around the vsearch module, in numpy: the TEXMEX .fvecs / .ivecs format and recall@k.

They match the C++ side (include/vsearch/vecs_io.hpp, recall.hpp), so Python numbers can be compared with the
C++ bench's. Pure Python: importable without the compiled module.
"""

import os

import numpy as np

__all__ = ["read_fvecs", "read_ivecs", "write_fvecs", "write_ivecs", "recall_at_k"]


def _read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        raise ValueError(f"{os.fspath(path)}: empty file")
    dim = int(raw[0])
    if dim <= 0 or raw.size % (dim + 1) != 0:
        raise ValueError(f"{os.fspath(path)}: size is not a whole number of rows of dimension {dim}")
    rows = raw.reshape(-1, dim + 1)
    if not (rows[:, 0] == dim).all():
        bad = int(np.argmax(rows[:, 0] != dim))
        raise ValueError(f"{os.fspath(path)}: row {bad} has dimension {int(rows[bad, 0])}, row 0 has {dim}")
    # rows[:, 1:] skips each row's header, so its rows are not packed (stride (dim+1)*4). One copy here makes the
    # result C-contiguous, which Index.add / search require: copying once at load time, never at search time.
    return np.ascontiguousarray(rows[:, 1:]).view(dtype)


def read_fvecs(path):
    """float32 array (n, dim), C-contiguous. Raises ValueError for a malformed file."""
    return _read_vecs(path, np.float32)


def read_ivecs(path):
    """int32 array (n, dim), C-contiguous (e.g. ground truth: the true neighbours' row numbers)."""
    return _read_vecs(path, np.int32)


def _write_vecs(path, x, dtype):
    x = np.asarray(x, dtype=dtype)
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError(f"need a 2-D array with at least one column, got shape {x.shape}")
    rows = np.empty((x.shape[0], x.shape[1] + 1), dtype=np.int32)
    rows[:, 0] = x.shape[1]
    rows[:, 1:] = x.view(np.int32)
    rows.tofile(path)


def write_fvecs(path, x):
    """Each row: int32 dim, then dim float32 values."""
    _write_vecs(path, x, np.float32)


def write_ivecs(path, x):
    """Each row: int32 dim, then dim int32 values."""
    _write_vecs(path, x, np.int32)


def recall_at_k(found, truth, k):
    """Mean over queries of |first k of found ∩ first k of truth| / k, as the C++ mean_recall_at_k.

    found: (nq, >=k) ids, e.g. Index.search's; padding (-1) counts as a miss, a repeated id counts once.
    truth: (nq, >=k) true neighbours, closest first. Raises ValueError if the shapes or k don't fit.
    """
    found, truth = np.asarray(found), np.asarray(truth)
    if found.ndim != 2 or truth.ndim != 2 or found.shape[0] != truth.shape[0]:
        raise ValueError(f"found {found.shape} and truth {truth.shape} must be 2-D with one row per query")
    if not 1 <= k <= truth.shape[1]:
        raise ValueError(f"k must be in [1, {truth.shape[1]}] (truth's row length), got {k}")
    top = found[:, :k].astype(np.int64)
    # A repeated id counts once: keep only its first appearance in each row.
    first = np.ones(top.shape, dtype=bool)
    for j in range(1, top.shape[1]):  # k is small (10, 100): a loop over columns, vectorised over queries
        first[:, j] = (top[:, j : j + 1] != top[:, :j]).all(axis=1)
    hits = (top[:, :, None] == truth[:, None, :k].astype(np.int64)).any(axis=2) & first
    return float(hits.sum(axis=1).mean() / k)
