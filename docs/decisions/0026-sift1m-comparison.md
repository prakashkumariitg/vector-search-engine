# 26. SIFT-1M against hnswlib and FAISS: one search thread and sixteen

Date: February session 6, toward gate B6 (done 20 Dec 2026) · Status: accepted

**Later changes** (the decision below is kept as it was made): [ADR 0028](0028-prefetching.md) ran the next
experiment, prefetching: the one-thread gap went from 1.30–1.45× to 1.02–1.07×; [ADR 0029](0029-why-behind-hnswlib.md)
explains the rest (instruction count).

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

`docs/results/compare-sift1m-1thread` and `-16threads` (raw runs, summary, config, environment; plots
`docs/compare-sift1m-1thread.png`, `-16threads.png`): WSL2 Ubuntu 26.04, GCC 15.2, Ryzen 7 7435HS, commit 5fb057a;
3 runs per library, interleaved and rotated; a pass is all 10,000 queries.

**At equal recall** (`python bench/compare.py --equal-recall FOLDER`: log QPS interpolated between sweep points,
never extrapolated):

| recall@10 | 1 thread: hnswlib / vsearch | 1 thread: FAISS / vsearch | 16 threads: hnswlib / vsearch | 16 threads: FAISS / vsearch |
|---:|---:|---:|---:|---:|
| 0.90 | 1.30× | 1.43× | 1.17× | 1.35× |
| 0.95 | 1.33× | 1.48× | 1.15× | 1.40× |
| 0.97 | 1.39× | 1.45× | 1.14× | 1.37× |
| 0.99 | 1.45× | 1.51× | 1.14× | 1.39× |

vsearch at recall 0.97: 2,537 QPS on one thread, 20,697 on 16 (hnswlib 3,519 / 23,518; FAISS 3,689 / 28,374).

**Latency**, one thread, each of the first 1,000 queries alone, at efSearch 80 (recall 0.974 / 0.974 / 0.978):
vsearch p50 428 µs, p99 719 µs; hnswlib 309 / 707; FAISS 332 / 660. Our median is ~35% higher, the tail about
the same.

**Build** on 16 threads, median of 3: vsearch 104.8 s, hnswlib 89.9 s, FAISS 100.2 s (one-thread comparison's
builds; the 16-thread comparison's: 101.3 / 90.8 / 102.7).

**Against the predictions (written in the lesson first):** one thread hnswlib 1.5–2× → **1.30–1.45×** (the AVX2
kernels closed more than I expected; it was ~3× on SIFT-small before them); FAISS "between us and hnswlib" →
**wrong: fastest, 1.43–1.51×**; 16 threads 1.3–1.8× → **1.14–1.17× hnswlib, 1.30–1.40× FAISS** (narrower, as
predicted: all three wait on the same memory); builds 50–70 s → **90–105 s, all three within 15%**.

**Reading it.** Same algorithm, same parameters, so recall at a given efSearch is nearly the same for all three
(FAISS a little higher, 0.978 vs 0.974 at ef 80: a different level seed and its own neighbour selection details).
The remaining gap is per-query cost: hnswlib keeps each node's vector and links together and prefetches the next
neighbours; neither is in vsearch. At 16 threads the gap to hnswlib nearly closes (1.15×), which fits a gap that is
mostly memory latency: when every core is waiting on memory, hiding latency in one thread matters less. Not
measured here; the next experiment would be prefetching in `search_layer`.

**Two things to know about these runs.**
- The "load before" column reads 25–100%: Linux's 1-minute load average, which still counts the previous worker's
  16-thread build or search, not other programs. The QPS ranges (min–max over 3 runs) are at most 16% of the
  median on one thread (hnswlib, ef 20) and 20% on 16 threads (vsearch, ef 40): smaller than the gaps quoted, which
  are ratios of medians.
- They are the second run. The first, with the same settings, wrote its results to `/tmp`, which on this Ubuntu is
  in memory; WSL shut down between commands and they were lost (the console tables survived and agree: e.g.
  hnswlib / vsearch at 0.97, 1.30× then, 1.39× now). Results now go to persistent disk and are copied in the same
  script.

## Consequences

- The claim to quote: **on SIFT-1M, at equal recall, hnswlib is 1.3–1.45× and FAISS 1.45–1.5× faster than vsearch
  on one thread; on 16 threads, 1.15× and 1.4×.** Before the AVX2 kernels, hnswlib was ~3× faster (SIFT-small).
- Build times are within 15% of each other on 16 threads.
- The SIFT-small comparison (ADR 0020, `docs/compare-siftsmall.png`) predates the AVX2 kernels and is kept as
  history; its plot was redrawn with the new label layout (same data).
- Next for speed, by the evidence: prefetching and node layout, measured the same way.
