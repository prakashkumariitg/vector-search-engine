# Measurement history

Results the README has replaced, kept as measured with their dates: they are the evidence behind "how the gap
closed" (hnswlib ~3× faster on SIFT-small before the AVX2 kernels; 1.30–1.45× on SIFT-1M before prefetching;
1.02–1.07× after). Current numbers: [the README](../README.md).

## First results (16 Dec 2026, before the AVX2 kernels)

> **Measured 16 Dec with the old one-accumulator distance loop**, before the AVX2 kernels: kept as measured. The
> same build today is 2.5× faster on SIFT-small HNSW search and 5.6× on brute force; see "Distance kernels".

Single thread, recall@10, k = 10. QPS: median of 3 separate runs, with the min–max range. "×" is the speed-up over
our brute force, measured **in the same interleaved runs**, on the same data, **at that recall**.

| Dataset | Index | efSearch | recall@10 | QPS (range) | µs/query | distances/query | × brute force |
|---|---|---|---|---|---|---|---|
| SIFT-small, 10,000 × 128 | brute force | – | 1.000 | 848 (847–859) | 1,179 | 10,000 | 1 |
| | HNSW | 10 | 0.937 | 26,550 (25,844–26,656) | 38 | 204 | 31 |
| | HNSW | 16 | 0.965 | 19,762 (19,614–19,770) | 51 | 262 | 23 |
| | HNSW | 20 | **0.980** | **16,399** (16,385–17,344) | 61 | 302 | **19** |
| | HNSW | 40 | 0.996 | 10,214 (9,889–10,564) | 98 | 482 | 12 |
| | HNSW | 160 | 1.000 | 3,623 (3,608–3,804) | 276 | 1,196 | 4.3 |
| Clustered, 200,000 × 128 | brute force | – | 1.000 | 42 (34–42) | 23,800 | 200,000 | 1 |
| | HNSW | 10 | 0.851 | 12,348 (9,770–12,506) | 81 | 285 | 294 |
| | HNSW | 20 | 0.960 | 9,442 (7,236–9,458) | 106 | 351 | 225 |
| | HNSW | 40 | **0.987** | **7,228** (5,481–7,255) | 138 | 423 | **172** |
| | HNSW | 100 | 1.000 | 4,877 (3,995–4,937) | 205 | 548 | 116 |

HNSW: M = 16, efConstruction = 200, heuristic neighbour selection, seed 42. Build (single thread): SIFT-small
3.1 s, 6.7 MiB (704 B/node); 200k 152 s (133–156), 134 MiB (702 B/node). Every graph passed all 8 invariant rules
before it was timed. The speed-up grows with n: HNSW's work grows roughly with log n, brute force's with n.

**Absolute QPS on this laptop drifts by about ±20% between sessions, even pinned** (SIFT-small at ef 20 measured
14,311 to 17,672 QPS on one day). Speed-ups hold within one interleaved run (19–21× at ef 20 in four runs) and
distance counts never vary; compare those, not raw QPS.

**How these were measured:** AMD Ryzen 7 7435HS (8 cores, 16 MB L3), 24 GB RAM, Windows 11 (Balanced power plan,
mains power), GCC 14.2 (MinGW-w64) `-O3 -DNDEBUG`, no `-march` flags, no SIMD. One search thread, **pinned to one
logical CPU**. 3 separate process runs per configuration, interleaved across configurations, by
`python scripts/run_results.py`. Each run: one warm-up pass, then the median of **101 timed passes** for HNSW (~1 s
per row; 10 ms passes proved too short to time) and of 5 (SIFT-small) or 3 (200k) for brute force. The timer
covers searches only. Recall@10 against exact ground truth (SIFT's official file; ours for the 200k set, computed
in float64). CPU load at run starts: 6–28% for the SIFT-small rows, 4–22% for the 200k rows. Ranges are min–max
across the 3 runs; on 200k one run in three is consistently ~18–20% faster or slower at everything, its build
included (a whole-process effect, unexplained, reported rather than dropped). Full tables, method and the
day-by-day measurements: [docs/results.md](results.md); ADR 0017.


## Against hnswlib and FAISS on SIFT-1M (before prefetching)

> Measured before prefetching (ADR 0028): with it, the one-thread gap is 1.02–1.07× (see the profiling section).

The same data, M 16, efConstruction 200, the same efSearch sweep and k, the same threads for every library, one
batch call per pass from Python, warm-up first, each library in its own process, 3 interleaved runs
([ADR 0026](decisions/0026-sift1m-comparison.md); configs `bench/compare_sift1m*.json`). Every library builds on
16 threads; search on one thread (pinned) and on 16.

![Recall vs QPS on SIFT-1M, one search thread: vsearch, hnswlib and FAISS](compare-sift1m-1thread.png)

At equal recall (log QPS interpolated between sweep points; `python bench/compare.py --equal-recall FOLDER`):

| recall@10 | vsearch QPS, 1 thread | hnswlib / vsearch | FAISS / vsearch | vsearch QPS, 16 threads | hnswlib / vsearch | FAISS / vsearch |
|---:|---:|---:|---:|---:|---:|---:|
| 0.90 | 5,039 | 1.30× | 1.43× | 39,960 | 1.17× | 1.35× |
| 0.95 | 3,241 | 1.33× | 1.48× | 26,117 | 1.15× | 1.40× |
| 0.97 | 2,537 | 1.39× | 1.45× | 20,697 | 1.14× | 1.37× |
| 0.99 | 1,458 | 1.45× | 1.51× | 12,255 | 1.14× | 1.39× |

- **hnswlib is 1.3–1.45× faster on one thread, 1.15× on 16; FAISS 1.45–1.5× and 1.4×.** Before our AVX2 kernels
  hnswlib was ~3× faster (SIFT-small, below). The rest of the gap is per-query cost: hnswlib keeps a node's vector
  and links together and prefetches the next neighbours; we do neither (not measured yet: the next experiment).
- Latency, one thread, ef 80 (recall 0.974): p50 / p99 **428 / 719 µs**; hnswlib 309 / 707; FAISS 332 / 660.
- Build on 16 threads: vsearch 105 s, hnswlib 90 s, FAISS 100 s.
- The 16-thread plot: [docs/compare-sift1m-16threads.png](compare-sift1m-16threads.png); raw outputs:
  [docs/results/compare-sift1m-1thread](results/compare-sift1m-1thread),
  [-16threads](results/compare-sift1m-16threads).


## Against hnswlib on SIFT-small (before the AVX2 kernels)

[hnswlib](https://github.com/nmslib/hnswlib) is the reference HNSW implementation, by the paper's first author.
> **Measured before our AVX2 kernels** (ours had no SIMD then; the AVX part of the gap was hnswlib's alone). Kept
> as history; the SIFT-1M comparison above is current. Re-run with the kernels at gate B6
> ([results](results/compare-siftsmall-avx2)): hnswlib's lead is now 1.19–1.42× at equal recall (was ~3×), and
> hnswlib without `-march=native` is level with us (1.00–1.21×).

Both libraries were built and searched with the same data and settings and timed the same way
([ADR 0020](decisions/0020-fair-comparison-with-hnswlib.md)):

![Recall vs QPS: vsearch and hnswlib on SIFT-small](compare-siftsmall.png)

**Setup.** SIFT-small (10,000 × 128, 100 queries), k = 10, M = 16, efConstruction = 200, efSearch 10–160, one
thread each, the same batch call from Python (all queries per call), only queries timed after a warm-up pass, each
point timed over ≥ 1 s, 5 runs in separate processes with the order rotating. AMD Ryzen 7 7435HS, WSL2 Ubuntu 26.04,
g++ 15.2, Python 3.14, hnswlib 0.8.0. Medians; bars and ranges are min–max over the 5 runs. Data:
[docs/results/compare-siftsmall](results/compare-siftsmall).

| efSearch | recall@10 vsearch / hnswlib | QPS vsearch | QPS hnswlib | hnswlib ÷ vsearch |
|---:|---|---:|---:|---:|
| 10 | 0.937 / 0.932 | 23,511 (22,287–23,867) | 77,673 (74,933–78,889) | 3.3× |
| 20 | 0.980 / 0.981 | 15,439 (14,870–15,614) | 45,533 (44,578–46,121) | 2.9× |
| 40 | 0.996 / 0.996 | 9,194 (9,017–9,263) | 26,676 (25,348–26,854) | 2.9× |
| 160 | 1.000 / 1.000 | 3,053 (2,990–3,218) | 8,868 (8,276–9,038) | 2.9× |

Build: 3.4 s (vsearch) vs 1.5 s (hnswlib).

**Reading.** At equal recall hnswlib answers about 3× as many queries per second (2.75–3.3× at efSearch 10 and 40
across the seven measurement sets taken that day). Recall per efSearch is the same within 0.005, as expected from the same algorithm with
different random levels.

**What the gap is made of: one part measured, the rest not yet.** hnswlib's default build uses `-march=native`,
which turns on its AVX distance code; ours is compiled without it (0 AVX instructions in the module). Rebuilt with
`HNSWLIB_NO_NATIVE=1` (verified: 0 AVX instructions, against 446), hnswlib is 1.2–1.3× slower, so **AVX accounts for
about 1.25× of the 3×**. hnswlib without AVX is still **2.3–2.5× faster** than vsearch. Candidates for that remainder,
none measured yet: its SSE distance code (still on: every x86-64 CPU has SSE; ours was a scalar loop then), its
memory layout (each node's vector and links in one block), and prefetching. Our AVX2 kernels (ADR 0023) since
addressed the first; the comparison is to be re-run (gate B6).

**Limits of this result.** One small dataset (10k vectors, 128 dims); a virtual machine: single runs vary 10–30%
in WSL2 whether pinned or not, and absolute QPS moved up to ~15% between sessions on the same day, while medians of
5 interleaved runs repeated within about 5%. Compare ratios inside one session, not numbers across sessions or
with the Windows table above. Reproduce in WSL: `bash bench/install_hnswlib_nonative.sh`, then
`python bench/compare.py` and `python bench/plot.py bench/results/<run>`.
