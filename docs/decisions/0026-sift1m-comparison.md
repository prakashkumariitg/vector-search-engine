# 26. SIFT-1M against hnswlib and FAISS: one search thread and sixteen

Date: February session 6, toward gate B6 (done 20 Dec 2026) · Status: accepted

## Context

Gate B6 asks for a fair SIFT-1M benchmark against hnswlib and FAISS IndexHNSWFlat: the same threads, the same
sweep, warm cache, configs committed, a recall-QPS plot and p50 / p99. The last comparison (ADR 0020) was SIFT-small,
one thread, before our AVX2 kernels: hnswlib was ~3× faster.

## Decision

- **`bench/compare.py` grows, the method doesn't:** FAISS as a third library; config `threads` (search) and
  `build_threads` (default: threads) passed to every library (vsearch `num_threads`, hnswlib `num_threads`, FAISS
  `omp_set_num_threads`); optional latency (`latency_queries`: each query timed alone, one thread, p50 / p99 by
  nearest rank). Same float32 arrays, M 16, efConstruction 200, the same efSearch sweep, k 10, one batch call per
  pass from Python, warm-up pass, separate processes, interleaved and rotated runs, environment recorded.
- **Two comparisons, two questions:** one search thread, pinned (code efficiency: kernels, layout, prefetching),
  and 16 search threads, unpinned (throughput on this machine, scaling included). Both build on 16 threads: nine
  single-threaded SIFT-1M builds would take hours and build speed isn't what this measures (build time is
  reported anyway). A multi-threaded build can't run under `taskset` (all 16 threads on one CPU), so the worker
  starts unpinned and pins its own thread right before the sweep; `compare()` refuses several search threads
  pinned to one CPU.
- **Python `num_threads`** (keyword-only) on `add` (`add_many`) and `search` (`search_many`); default 1 keeps the
  old behaviour, and search answers are identical for any thread count (tested).
- **Configs committed:** `bench/compare_sift1m.json`, `bench/compare_sift1m_16threads.json`.
- **Plot colours:** only slots 1-3 of the reference palette pass the validator when every pair of curves can meet;
  slot 4 (yellow) against hnswlib's orange fails the normal-vision floor (dE 12.4 < 15) and slots 5-8 each fail
  against blue or orange. FAISS and hnswlib-nonative share slot 3 and `plot.py` refuses a chart with both.

## Measured

RESULTS

## Consequences

CONSEQUENCES
