# 19. The Python API: strict float32 input, fixed-shape padded results, whole-batch checks

Date: 9 Jan 2027 (done 19 Dec 2026) · Status: accepted

**Later changes** (the decision below is kept as it was made): [ADR 0024](0024-concurrent-search.md) the
`thread_local` visited table is now a pool; [ADR 0030](0030-round-2-scalar-quantization.md) added
`vsearch.ScalarQuantizer`; [ADR 0033](0033-tombstone-deletes.md) added `Index.remove`.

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
- Not yet: a pip-installable package (the module is built by CMake with `-DVSEARCH_BUILD_PYTHON=ON`). Zero-copy
  and the GIL: session 3, below; save / load and parity with the C++ bench: session 4, below.

## Session 3 (13 Jan 2027, done 20 Dec 2026): zero-copy, the GIL, and the lock that replaces it

6. **Inputs are read in place, and that is tested, not assumed.** The module records the address it read the last
   input from (`_last_input_address`, a test hook); tests require it to equal `arr.ctypes.data`, including for a
   view that starts mid-array. Ids are small, so they may be converted (any integer dtype, or a Python list); the
   converted array is held in a named variable for as long as it is read. Session 2 read through a view of a
   temporary, a use-after-free that tests on int64 ids never hit and AddressSanitizer reports
   (`scripts/test_python_asan.sh`, which runs pytest against a module built with ASan and UBSan).
7. **Results are numpy-owned arrays that C++ fills in place.** numpy allocates them before the search, so they own
   their memory and outlive the index. Alternative: allocate in C++ and hand the buffer over with a capsule that
   frees it; that is needed only when C++ must own memory first, and it adds a lifetime to get wrong.
8. **`add` and `search` release the GIL while the C++ runs.** All checks and allocations come first, with the GIL;
   inside the released block nothing touches Python. Other Python threads keep running, and several searching
   threads use several cores.
9. **A reader-writer lock replaces the GIL's protection:** searches share it (`HnswIndex::search` is const and its
   visited table is `thread_local`), `add` takes it alone, and the "id already present" check runs under the
   exclusive lock, so two racing adds can't both pass it. Order: release the GIL, then lock. A thread holding the
   lock never waits for the GIL, so the two can't deadlock.
10. **Writers go first.** glibc's `shared_mutex` admits new readers while a writer waits: with three threads
    searching in a loop, adding 5000 rows took 189 s instead of 1 s. A turnstile mutex fixes it: a writer holds it
    while waiting, and readers pass through it before sharing the lock. Alternative: per-query locking, rejected
    because the reader preference stays and a waiting writer still starves.

Consequences of session 3:

- 42 Python tests (11 s; about 2 min under ASan and UBSan), including addresses, ownership, the GIL released in
  both calls (the main thread's longest pause stays under a quarter of the call), concurrent searches equal to one
  thread, adds during searches building the graph a sequential build gives, racing duplicate adds that never half
  apply, and adds that finish within 10× their solo time while searches run.
- Eight planted bugs: a copy of the input in add or search; the GIL kept in search or add; no exclusive lock; the
  duplicate check outside the lock; readers skipping the turnstile; and the session 2 dangling view, which only
  ASan catches. All are caught. The missing lock is a race and was caught in 2 of 3 runs; ThreadSanitizer (B6)
  is the deterministic check.
- Two tests first passed for the wrong reason and were fixed. The GIL test started its clock after
  `Thread.start()`, which can return only after a GIL-holding call has finished. ASan reports were swallowed by
  pytest's fd capture, leaving a bare exit 1, so the script now passes `--capture=sys`.

## Session 4 (16 Jan 2027, done 20 Dec 2026): save / load, and parity with C++

11. **`Index.save(path)` and `Index.load(path)` call the C++ save / load (ADR 0016), so the file is one format for
    both languages.** Paths are `str` or `os.PathLike`. A loaded index takes its metric and parameters from the
    file (new C++ getter `HnswIndex::metric()`; new property `seed`). The GIL is released for the I/O; `save`
    takes the shared lock (searches go on, an add waits), `load` none (the new index isn't shared yet).
12. **Errors: a bad file raises `vsearch.FormatError`, a subclass of `ValueError`; a file that can't be opened or
    written raises `OSError`.** A bad file is bad input, so `except ValueError` catches it. Alternative: pybind11's
    default, `RuntimeError` for both, rejected because the caller can't tell "fix the file" from "fix the path".
13. **Parity is checked at three strengths, strongest last: equal recall, equal answers per query, equal bytes.**
    On SIFT-small (m 16, efConstruction 200, seed 42), Python's recall@10 equals the C++ bench's at ef 10 / 20 / 40
    (0.9370 / 0.9800 / 0.9960); ids and distances equal the C++ index's, per query; and the file Python saves is
    byte-identical to the one the bench saves, so every later answer must agree too. A Python-saved file loads in
    the bench and the reverse. On random data the files are identical for all three metrics.
14. **Numpy helpers live in `python/vsearch_tools.py` (pure Python):** `read_fvecs` / `read_ivecs` /
    `write_fvecs` / `write_ivecs` and `recall_at_k`, matching the C++ `vecs_io` and `mean_recall_at_k` (a
    repeated id counts once; padding is a miss). The readers check every row's header and return C-contiguous
    arrays: slicing off the headers leaves strided rows, which `search` would reject, so they copy once at load
    time and searches never copy.

Consequences of session 4:

- 66 Python tests (about 30 s; SIFT-small tests skip without `data/`, like the C++ ones, and ran here).
- Ten planted bugs caught: a loaded index naming the wrong metric; Python passing a different seed (13 tests
  fail, among them the byte comparisons); `FormatError` not a `ValueError`; open failures not `OSError`; `load`
  turning a bad file into `OSError`; the reader returning strided rows, reading ivecs as float32 or skipping the
  header check; recall counting repeated ids or using all 100 true neighbours instead of the top k.
- A planted bug that survived showed dead code: `save` caught `FormatError`, which it never throws. The catch was
  removed.
