# 24. Concurrent search: a batch API, a pool of visited tables, and ThreadSanitizer

Date: February session 4, toward gate B6 (done 20 Dec 2026) · Status: accepted

## Context

Gate B6 asks for concurrent search (and a parallel build, next), ThreadSanitizer in CI, and latency percentiles.
Search was already `const`, reading only the graph, the vectors and the id table; its one piece of writable
scratch, the visited table, was `thread_local` (ADR 0010), so searches from several threads were meant to be safe.
Nothing tested that, and the Python bindings already rely on it (ADR 0019's reader-writer lock lets any number of
searches run at once).

## Decision

- **`HnswIndex::search_many(queries, k, ef, threads, stats)`:** searches a block of queries on `threads` threads
  (0: one per hardware thread). Threads take the next query from a shared atomic counter (load balances itself:
  queries differ in cost); results go into a vector sized up front, each slot written by one thread only; distance
  counts are kept per thread and summed after `join` (join orders everything before it). The first exception
  stops the batch and is rethrown to the caller. Result i equals `search(query i)` exactly.
- **A pool of visited tables replaces `thread_local`** (`VisitedPool`, in both `HnswIndex` and `NswIndex`): a
  search borrows a table under a mutex and gives it back when done (RAII lease). At most one table per thread that
  searched at the same time; no allocation per query once warm; one uncontended lock per query (tens of ns against
  ~280 µs for a SIFT-1M query). Copying or moving an index gives the copy an empty pool (scratch isn't state).
  hnswlib does the same (its `VisitedListPool`).
- **ThreadSanitizer:** CMake option `VSEARCH_TSAN` (GCC/Clang; refuses to combine with ASan) and a CI job
  "clang, ThreadSanitizer" that runs the whole suite under TSan with `halt_on_error=1`. The job lowers
  `vm.mmap_rnd_bits` to 28 first: newer kernels randomise memory mappings over more bits than TSan's fixed layout
  allows, and it aborts at start otherwise.
- **Bench:** `--threads N` (HNSW) times `search_many` batches; `latency` lines give p50 / p99 / max per efSearch,
  each query timed alone on one thread. The sweep table keeps its five columns (scripts parse it); with N threads
  its "us/query" is wall time per query (1 / QPS), not latency. `scripts/thread_scaling.py` runs thread counts
  interleaved and checks that recall and distances are identical for every count.

## Why the pool: `thread_local` crashed on MinGW

The first concurrency test crashed the test process in 16 of 20 runs on Windows with heap corruption (0xc0000374),
and never on Linux. A 20-line program with none of this project's code, threads touching a `thread_local
std::vector`, reproduced it:

| Program | Crashes |
|---|---|
| MinGW-w64 GCC 14.2 (posix threads, UCRT), `thread_local std::vector` (has a destructor) | 29 / 30 |
| The same, `thread_local` pointer, no destructor | 0 / 30 |
| Linux GCC 15, the `std::vector` program | 0 / 30 |

So: a toolchain defect around destroying `thread_local` objects when a thread exits, not a race in our code. (My
first repro had its own out-of-bounds write, `size < n` for `n >= size`, and crashed everywhere: the two controls
showed that before any conclusion was drawn.) Options: work around it with a leaked `thread_local` pointer (memory
lost per thread, and it still relies on TLS behaving), require a different toolchain (MinGW is a supported build),
or stop depending on `thread_local` destructors. The pool is portable, has no per-thread lifetime, and costs one
lock per query. With it: 0 crashes in 30 runs.

## Tests (`tests/test_concurrent_search.cpp`)

- `search_many` equals one-at-a-time search, ids and distances exactly, for 1, 2, 3, 8 and 16 threads, with the
  same total distance count; 0 threads; more threads than queries; no queries; a partial vector is rejected; a
  non-finite query in the middle of a batch rethrows (1 and 4 threads).
- 8 plain threads call `search` on one index, 3 rounds each, starting at different queries: every answer equals the
  single-threaded one. The same for `NswIndex`. These give TSan real overlap to watch.
- The pool: two leases at once are different tables, returned tables are reused, a copy starts empty.

**Planted races** (TSan in WSL, GCC 15; then the same plant without TSan, Windows Release, 10 runs):

| Plant | TSan | Without TSan |
|---|---|---|
| One visited table shared by every search | 18 reports, exact lines | (not run: crashes) |
| `search_many` sums distance counts into one plain variable | 2 reports | **passed 7 of 10** |
| The pool gives tables back without its mutex | 11 reports | failed or crashed 10 of 10 |

The second row is why TSan is in CI: a lost-update race that gives right answers most of the time.

## Measured

`docs/results/threads-20261220`: SIFT-1M, saved M 16 / efC 200 index, Windows, GCC 14.2, AVX2; 3 runs per thread
count, interleaved, unpinned; CPU load before runs 1–39%. Recall and distances identical for every count.

| threads | ef 40 (0.927) | ef 80 (0.974) | ef 200 (0.996) |
|---:|---:|---:|---:|
| 1 | 5,243 QPS | 2,882 | 1,296 |
| 2 | 1.86× | 2.14× | 2.14× |
| 4 | 3.20× | 3.23× | 3.26× |
| 8 (one per core) | 5.26× | 5.43× | 5.45× |
| 16 (SMT) | **7.71×** (40,425) | **7.95×** (22,902) | **8.00×** (10,371) |

Latency, one thread, each query timed alone: ef 80 p50 341 µs, p99 653 µs (ef 40: 182 / 366; ef 200: 732 / 1,324).

**Against the predictions (written in the lesson first):** 8 threads 6–7× → **5.4×** (lower); SMT +20–40% →
**+46–48%** (higher). Both point the same way: each thread spends much of its time waiting on memory (random reads
through 512 MB), which SMT's second thread fills. Bandwidth isn't the limit: 16 threads at ef 80 read about 22,902 ×
1,457 × 512 B ≈ 17 GB/s. Likely contributors, not measured: the laptop's clock dropping as more cores are busy, and
the shared 16 MB L3. The 2-thread 107% per thread comes from a noisy 1-thread baseline (range 16%, unpinned).

**The pool costs nothing measurable:** pinned A/B on the same index, 3 interleaved runs each, ef 80, one thread:
`thread_local` (commit 4ee0d61) 3,139 QPS median, pool 3,123 (−0.5%, inside the pool's own 3,085–3,474 range).

## Consequences

- Concurrent search is tested and checked by TSan on every push; the Python bindings' "many searches at once" now
  rests on tested code.
- `search_many` starts its threads per call: fine for batches of thousands of queries, costly for small ones
  (SIFT-small's 100-query batch at ef 20: 4 threads gave 1.5×). A persistent thread pool would fix that; not done.
- Not done here: parallel build (next session; insert writes the graph, so it needs per-node locks), and
  search during insert (still excluded: the bindings' lock, and the C++ API says so).
