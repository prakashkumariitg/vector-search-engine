# SIFT-1M under the full method (20 Dec 2026)

`python scripts/run_results.py --only sift1m_brute,sift1m_hnsw --runs 3`, commit baabcd6 (AVX2 distance kernel).
Windows 11, AMD Ryzen 7 7435HS, GCC 14.2 (MinGW-w64) -O3, one thread pinned to CPU 2; 3 separate runs per
configuration, interleaved; CPU load before runs 0–10%. Each HNSW run built its own index. Medians (min–max).
Recall and distances per query were identical in all 3 runs. Raw outputs: the `.txt` files here.

**HNSW, M 16, efConstruction 200, seed 42.** Build **576 s** (575.6–578.0). Index 673 MiB = **706 B per vector**
(vector 512, links 145, ids 40, bookkeeping 8). Process peak 1,253 MiB (1,251–1,253), dataset included. All 8 graph
rules hold; unreachable from the entry point: 0 on layer 0, 3 on layer 1.

| efSearch | recall@10 | QPS, median (min–max) | µs / query | distances / query | speed-up vs brute force |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.707 | 16,479 (16,354–16,857) | 60.7 | 372 | 544× |
| 20 | 0.838 | 10,598 (10,345–10,828) | 94.4 | 544 | 350× |
| 40 | 0.927 | 6,273 (6,210–6,481) | 159.4 | 862 | 207× |
| 80 | **0.974** | **3,511** (3,486–3,518) | 284.8 | 1,457 | **116×** |
| 120 | 0.988 | 2,475 (2,463–2,508) | 404.0 | 2,014 | 82× |
| 200 | 0.996 | 1,583 (1,581–1,585) | 631.7 | 3,046 | 52× |

**Brute force (same run, AVX2), first 1,000 queries:** 33.0 s per pass (32.8–33.1), **30.3 QPS**, 33 ms per query;
process peak 1,042 MiB (the dataset plus the index's copy). Recall@10 0.999 against the official file, not 1.000:
brute force is exact, so these are ids at rank 10 that differ from the file; on 1,000 sampled queries the SIFT-1M
test verified every differing id as an exact tie (these 1,000 queries weren't checked one by one).

**Per distance:** brute force 33 ns (a sequential scan the hardware prefetcher follows), HNSW 195 ns at ef 80
(random jumps through 512 MB). HNSW computes 686× fewer distances than brute force at ef 80 but is 116× faster.

QPS on this laptop drifts ~±20% between sessions (ADR 0017); the speed-ups come from one interleaved run.
