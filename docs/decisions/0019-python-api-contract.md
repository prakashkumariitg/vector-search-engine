# 19. The Python API: strict float32 input, fixed-shape padded results, whole-batch checks

Date: 9 Jan 2027 (done 19 Dec 2026) · Status: accepted

## Context

`vsearch.Index` (pybind11, built in WSL per ADR 0018) wraps `HnswIndex`. The Python API has to decide what it
accepts, what shape it returns, and what a failing batch leaves behind. The users it must serve first are our own
benchmark harness and the comparison with hnswlib, where hidden copies or silently converted inputs would distort
numbers.

## Decision

**API.** `Index(dim, metric="l2" | "ip" | "cosine", m=16, ef_construction=200, seed=42)`;
`add(ids, vectors)`; `search(queries, k, ef=40) -> (ids, distances)`; `len()`, `repr()`, read-only `dim`, `metric`,
`m`, `ef_construction`.

1. **Vectors and queries must be float32, C-contiguous, 2-D with `dim` columns, or `ValueError`** naming the fix
   (`np.asarray(x, dtype=np.float32)`, `np.ascontiguousarray(x)`, `x.reshape(1, -1)`). Alternative: pybind11's
   `forcecast`, which converts anything, rejected: float64 is numpy's default, so most callers would get a silent
   full copy (2× the memory of the float32 data, plus time), and a benchmark would measure the conversion.
2. **Results are two arrays of shape `[nq, k]`: ids int64 and distances float32, closest first.** When the index has
   fewer than k vectors, rows are **padded with id −1 and distance +inf** (FAISS's convention). Alternative: raise,
   as hnswlib does; rejected because "fewer results than asked" isn't an error and the C++ API already returns fewer.
   Because results are int64, **ids must be in [0, 2^63)**; larger uint64 ids are rejected on input.
3. **A batch is checked whole before any row is added:** shapes, ids (integers, non-negative, unique in the batch,
   not already present), finite values, and no all-zero rows for cosine. Alternative: let the C++ `add` throw
   mid-batch, which leaves the rows before the bad one added; a caller retrying the batch would then hit
   "already present". Cost: one extra pass over the batch, negligible next to inserting.
4. **C++ exceptions keep their meaning:** `std::invalid_argument` (e.g. m < 2) arrives as `ValueError`,
   `std::runtime_error` as `RuntimeError`, by pybind11's standard translation.
5. **Correctness is proven by exact equality with C++**, not by recall: `tools/reference_search.cpp` builds the same
   index from the same file and writes its answers; pytest requires the Python results to be **bit-for-bit equal**
   (ids and distances, all three metrics). A binding bug such as a row offset can still give high recall.

## Consequences

- 24 Python tests: equality with C++ (3 metrics), user ids mapped through (large, scattered), batching and one-query
  calls give identical rows, distances re-computed by numpy, recall ≥ 0.95 against numpy brute force, padding,
  properties, and 14 hostile-input cases that must raise and leave the index unchanged.
- Nine planted bugs in the binding (row offset, missing dtype or contiguity check, padding 0 instead of inf, every
  result the best hit, negative ids, late duplicate check, NaN and zero-row pre-checks removed) all fail tests.
- Not yet: proving no copy is made and releasing the GIL during long calls (session 3), save / load from Python
  (session 4), a pip-installable package (the module is built by CMake with `-DVSEARCH_BUILD_PYTHON=ON`).
