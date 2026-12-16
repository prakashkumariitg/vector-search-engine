# Results

The README's headline table, in full, with the method, how the method was arrived at, and every measurement taken
during development. ADR 0017 explains the reporting rules.

## Machine and build

| | |
|---|---|
| CPU | AMD Ryzen 7 7435HS: 8 cores / 16 threads, L2 512 KB per core, L3 16 MB |
| RAM | 24 GB |
| OS | Windows 11 Home (build 26300), Balanced power plan, on mains power |
| Compiler | GCC 14.2.0 (MinGW-w64 UCRT), `-O3 -DNDEBUG`, no `-march`, no SIMD intrinsics; Ninja, CMake 3.31 |
| Threads | 1 (search and build) |

## Method

- `python scripts/run_results.py`: each configuration runs as **3 separate processes**, interleaved (A B C D,
  A B C D, A B C D), each **pinned to logical CPU 2**. CPU load is sampled before every start.
- Inside a run, `vsearch_bench` does one warm-up pass over all queries, then **101 timed passes for HNSW rows**
  (~1 s per row; Day 18 showed 10 ms passes are too short to time), 5 for SIFT-small brute force and 3 for 200k
  brute force (0.1–3 s each), and reports the median pass. The timer covers only the searches.
- Reported: the median of the 3 runs' QPS, with the min–max range. Recall@10 and distances per query were
  identical in every run of every configuration (the build is deterministic: seed 42).
- Ground truth: SIFT-small's official file (our brute force reproduces it: ADR 0002); for the 200k set, computed
  in float64 by `scripts/make_clustered.py` (our brute force agrees: recall 1.0 at 1, 10 and 100).
- Datasets: SIFT-small (10,000 × 128 base, 100 queries). Clustered 200k: 200,000 × 128, 1,000 Gaussian clusters
  (spread 0.3), 100 queries, seed 7: 100 MB of vectors, 6× the L3 cache.

## Current results (16 Dec 2026, Gate B-MVP, Day 18)

Two interleaved runs, each with brute force and HNSW together so the speed-ups come from the same runs. HNSW rows
use 101 timed passes (Day 18: 10 ms passes were too short). The 200k rows come from a full four-configuration run
whose 200k starts were all quiet (4–22%); that run's SIFT-small starts hit another session's load (up to 50%), so
SIFT-small was re-run on its own.

### SIFT-small (brute force and HNSW interleaved)

Date: 2026-12-16. Machine: AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD, Windows 11. Bench: GCC 14.2.0; NDEBUG, optimised; 64-bit; 1 logical CPU usable (pinned); searches run on 1 thread.
3 separate runs per configuration, interleaved, each pinned to logical CPU 2; CPU load before runs: 6–28%.

#### SIFT-small, brute force

| efSearch | recall@10 | QPS, median (min–max) | µs/query | distances/query |
|---|---|---|---|---|
| exact | 1.000 | 848 (847–859; range 1%) | 1,179.2 | 10,000 |

#### SIFT-small, HNSW M 16, efC 200

Build: 3.1 s (3.1–3.2). Memory: 6.71 MiB (704 B/node). Check: all 8 rules hold; unreachable from the entry point, per layer: L0 0 L1 0 L2 0 L3 0.

| efSearch | recall@10 | QPS, median (min–max) | µs/query | distances/query |
|---|---|---|---|---|
| 10 | 0.937 | 26,550 (25,844–26,656; range 3%) | 37.7 | 204 |
| 16 | 0.965 | 19,762 (19,614–19,770; range 1%) | 50.6 | 262 |
| 20 | 0.980 | 16,399 (16,385–17,344; range 6%) | 61.0 | 302 |
| 40 | 0.996 | 10,214 (9,889–10,564; range 7%) | 97.9 | 482 |
| 80 | 0.998 | 6,028 (6,018–6,323; range 5%) | 165.9 | 770 |
| 160 | 1.000 | 3,623 (3,608–3,804; range 5%) | 276.0 | 1,196 |

### 200k clustered (from the full run)

#### 200k clustered, brute force

| efSearch | recall@10 | QPS, median (min–max) | µs/query | distances/query |
|---|---|---|---|---|
| exact | 1.000 | 42 (34–42; range 19%) | 23,809.5 | 200,000 |

#### 200k clustered, HNSW M 16, efC 200

Build: 152.0 s (133.1–156.1). Memory: 133.89 MiB (702 B/node). Check: all 8 rules hold; unreachable from the entry point, per layer: L0 34 L1 13 L2 2 L3 0 L4 0.

| efSearch | recall@10 | QPS, median (min–max) | µs/query | distances/query |
|---|---|---|---|---|
| 10 | 0.851 | 12,348 (9,770–12,506; range 22%) | 81.0 | 285 |
| 20 | 0.960 | 9,442 (7,236–9,458; range 24%) | 105.9 | 351 |
| 40 | 0.987 | 7,228 (5,481–7,255; range 25%) | 138.4 | 423 |
| 100 | 1.000 | 4,877 (3,995–4,937; range 19%) | 205.0 | 548 |

### Drift between sessions

Pinned and quiet, SIFT-small HNSW at ef 20 measured 14,738 (Day 17), 14,311, 17,672 and 16,399 QPS on the same day;
brute force 709, 851, 844, 848. The two workloads drift by different amounts (brute force streams memory and is
compute-bound; HNSW is latency-bound), so a ratio built from two different sessions is wrong (16.8× from mixing
sessions, against 19–21× within each interleaved run). Distance counts are identical in every run of every session.

## How the method was arrived at

The same SIFT-small configurations measured three ways on the same day:

| Condition | CPU load at starts | Brute force QPS (range) | HNSW ef 20 QPS (range) | HNSW ÷ brute |
|---|---|---|---|---|
| Another session's load test running | 1–71% | 740 (713–837; 17%) | 12,206 (11,739–16,037; 35%) | 16.5 |
| Quiet, unpinned | 1–16% | 810 (655–811; 19%) | 17,033 (14,030–17,606; 21%) | 21.0 |
| **Quiet, pinned to one CPU (used)** | 1–16% | **709 (706–715; 1%)** | **14,738 (14,549–14,777; 2%)** | **20.8** |

- **Load** widened the ranges (up to 48%) and changed the ratio, so those numbers were discarded.
- **Quiet but unpinned** still varied ~20%. Not heat: a run after a 2.5-minute 200k build was no slower than one
  before it. Not background work: 3–6% load. Pinning alone cut the range from 21% to 2% (5 alternating pairs:
  pinned 14,265–14,533 QPS, unpinned 11,639–14,635), so the variation came from the thread landing on different
  cores with different boost behaviour.
- **Pinned medians are lower** than the best unpinned runs: CPU 2 is not the fastest-boosting core. Absolute QPS
  depends on the core; the **speed-up ratio (20.8 vs 21.0) and the distance counts don't**. Those are the numbers
  to compare across machines.
- **Still unexplained:** on the 200k set one pinned run was ~20% faster at everything, its build included (128 s
  vs 150 s); the other two agree within 4%. The workload is memory-bound; physical page placement is a plausible
  cause, not a proven one. Reported as the range rather than dropped.

## Development measurements (as recorded on the day)

**Correction (Day 18):** the flat layout's "median ≈ +20%" on 200k below was overstated (unpinned, 10 ms passes);
re-measured pinned with 101 passes it is ≈ +7–8% (9 of 9 row-pairs faster), builds ≈ 10% faster. ADR 0015.

Kept because they explain the design. **They don't describe the current code** (some predate the heuristic, the
flat layout or the visited table; some were taken under load, as their notes say); the tables above do.

### Milestones, one line each (as recorded on the day)

Hardware: AMD Ryzen 7 7435HS, single thread, Release (GCC 14, -O3). SIFT-small: 10,000 × 128, 100 queries.

| What | Result |
|---|---|
| Brute force vs the official ground truth (top-100, 100 queries) | same distance at all 10,000 ranks; 18 ids differ, all exact ties; recall@10 = 1.0 |
| Brute force speed | 1,232 µs/query (811 QPS), median of 7 passes |
| Graph beam search, 2,000-node kNN graph (16 dims, test data) | recall@10 0.825 / 0.939 / 0.98 / 1.0 at ef 10 / 20 / 40 / 80; ef = 10 examines 260 of 2,000 nodes |
| Flat NSW, SIFT-small (m = 16, efConstruction = 200, build 5.2 s) | see the table below; 0 of 10,000 nodes unreachable |
| Random levels, M = 16, 1,000,000 draws | layers 1–4 hold 62,350 / 3,877 / 243 / 13 nodes (expected n/16^l: 62,500 / 3,906 / 244 / 15) |
| HNSW insertion, SIFT-small (m = 16, efConstruction = 200) | build 4.7 s; layers 10,000 / 606 / 35 / 1; layer 1 splits into two islands (317 + 289) with simple neighbour selection: the paper's Fig. 2 problem, fixed by the heuristic later |
| **HNSW, Gate B2** (fresh clone; M = 16, efC = 200, heuristic; build 4.0 s; all invariants hold) | recall@10 **0.965 at ef 16** (18,700 QPS), 0.980 at ef 20 (15,400–16,600 QPS, 302 distances/query; brute force 811 QPS, 10,000 distances), 0.996 at ef 40. ADR 0014 |
| **Flat link layout** (Day 15, ADR 0015; identical recall and distance counts) | 200k × 128 clustered (100 MB, beyond L3): search +1.5–37% (median ≈ +20%), build 11–13% faster; SIFT-small (fits in L3): ≈ +2%, noise. Heap blocks 20,643 → 4, 738 → 704 B/node |
| **Save / load** (Day 16, ADR 0016; identical answers and distance counts after loading) | SIFT-small: 5.7 MiB file, save 0.02 s, **load 0.034 s vs build 3.2 s**. 200k: 113.5 MiB, save 0.41 s, **load 0.45 s vs build 138 s** (read 0.05, checksum 0.19, invariant check 0.10). The checker's per-list hash set was half of the first 0.70 s load; a sorted copy fixed it |
| Why that slow | one float accumulator: each add waits for the last. 4 accumulators: 3.4× faster (scratch test). SIMD comes at gate B5 |


### Flat NSW vs brute force, SIFT-small, recall@10

| efSearch | recall@10 | µs/query | QPS |
|---|---|---|---|
| 10 | 0.802 | 96 | 10,378 |
| 20 | 0.877 | 142 | 7,050 |
| 40 | 0.936 | 203 | 4,927 |
| 80 | 0.970 | 308 | 3,252 |
| 160 | 1.000 | 489 | 2,045 |
| brute force | 1.000 | 1,283 | 780 |

Median of 5 passes, single thread, same machine. At 10,000 vectors the gap is modest; it grows with n.

### HNSW, SIFT-small, recall@10 (m = 16, efConstruction = 200, simple neighbour selection: the Day 9–10 baseline)

| efSearch | recall@10 | distances/query | µs/query HNSW | µs/query flat NSW (recall) |
|---|---|---|---|---|
| 10 | 0.909 | 222 | 62 | 76 (0.802) |
| 20 | 0.957 | 311 | 97 | 115 (0.877) |
| 40 | 0.997 | 461 | 155 | 178 (0.936) |
| 80 | 1.000 | 704 | 240 | 252 (0.970) |
| 160 | 1.000 | 1,077 | 380 | 414 (1.000) |

µs: median of 3 interleaved bench runs, each the median of 5 passes, **taken with the machine at 100% CPU load**
(other processes); upper bounds, spread up to ±40%. On a quiet moment the same HNSW build ran ef 10 in 41.5 µs.
Distances/query are exact and identical every run. Brute force: 10,000 distances per query.

Day 10 changes behind these numbers (ADR 0010): the visited set became an epoch-marked array (search 1.8×
faster in an interleaved before/after: 78 → 42 µs at ef 10, 167 → 94 µs at ef 40); link lists are allocated
once at cap + 1 and `reserve(n)` sizes the vectors exactly (memory 10.67 → 7.04 MiB).

Layer 1 of this graph has an island (Day 8). 66 queries whose region lies in it: recall@10 0.901 vs 0.924 for the
other 34 at ef 10, 0.995 vs 1.000 at ef 40. A build without the island (upper cap 24) gives the same overall
recall (0.909 at ef 10): at 10,000 vectors layer 0 makes up for it. To re-check at 1M vectors.

### Parameter sweep, SIFT-small (simple neighbour selection)

Fastest efSearch (of 10, 20, 40, 80, 120, 160, 200) reaching recall@10 ≥ 0.95:

| M | efConstruction | build s | memory MiB (B/node) | efSearch | recall@10 | distances/query |
|---|---|---|---|---|---|---|
| 8 | 100 / 200 / 400 | 1.3 / 2.2 / 3.6 | 6.45 (677) | **never**: stops at 0.939 | 0.939 at ef 200 | 842 |
| 16 | 100 / 200 / 400 | 2.1 / 3.8 / 5.4 | 7.04 (738) | 20 | 0.957 | 311 |
| 32 | 100 / 200 / 400 | 4.9 / 5.3 / 7.3 | 8.25 (865) | 10 | 0.968 | 341 |

- **efConstruction saturates:** 100, 200 and 400 give the same recall (within 0.003) at every M; only build time
  grows.
- **M = 8 has a hard ceiling of 0.939:** 661 of 10,000 layer-0 nodes are unreachable from the entry point (islands;
  only 7 have no incoming link), and exactly the 61 of 1,000 true top-10 neighbours inside them are what even
  ef 2000 misses. 1 − 61/1000 = 0.939. No efSearch fixes this; better links (the heuristic) should.
- **M = 32 sat at 0.99 until ef 200 because of one query:** query 85's whole beam converged in the wrong region
  (recall 0.1) up to ef 120. On the M = 16 graph it's fine. With 100 queries one query is 0.009 of the mean.
- Memory: vectors 512 B/node dominate; links grow with M (73 / 136 / 264 B/node); ~40 B/node of `std::vector`
  headers plus ~20,000 separate heap blocks, which a flat link array (later) removes.

### Neighbour selection: simple vs heuristic (Day 11, ADR 0011)

SIFT-small, efConstruction 200. Recall and distances per query (exact, load-independent):

| | simple | heuristic (default) |
|---|---|---|
| M = 8: unreachable layer-0 nodes; best recall@10 | 661; 0.938 (a ceiling) | 0; 1.000 |
| M = 16: unreachable layer-1 nodes | 294 (two islands) | 0 |
| M = 16, ef 10: recall@10 (distances) | 0.909 (222) | 0.937 (204) |
| M = 16, ef 20: recall@10 (distances) | 0.957 (311) | 0.980 (302) |
| M = 32, ef 40: recall@10 | 0.989 | 0.996 |
| layer-0 links per node, M = 16 | 25.8 | 17.3 |

Recall ≥ 0.98 at M = 16 costs 302 distances per query instead of 461 (−35%). `keep_pruned` (fill to M with
skipped candidates) is off: slightly higher recall per ef, more work per unit of recall, slower builds.

### Graph invariants (Day 12, ADR 0012)

`HnswIndex::check()` verifies 8 rules (caps, no self or duplicate links, links to existing nodes on that layer,
entry point on the top layer, layer sizes, id map, vector storage) and reports unreachable nodes per layer. It
runs after every build in the tests. SIFT-small: all rules hold, 0 unreachable on every layer. Found on day one:
inner product leaves nodes unreachable even with the heuristic (58 of 1,500 random vectors; L2: 0).

### Metrics and edge cases (Day 13, ADR 0013)

`Metric::kL2`, `kInnerProduct` and `kCosine` (normalised on add and query; distance 1 − cos; zero vector
rejected). Raw inner product is not a distance: on 1,500 random vectors it leaves 58 nodes unreachable, **all**
from the shorter half by length, while long vectors become hubs. Cosine on the same data: 0. Known limit: a group
of identical vectors at least as large as the layer-0 cap (2M) forms a closed island; dedupe on insert if needed.

### A dataset bigger than the cache

`python scripts/make_clustered.py` writes `data/clustered200k/` (200,000 × 128 clustered vectors, 100 queries,
exact top-100 truth; seed 7; needs numpy). Use it to measure anything memory-bound: SIFT-small fits in a 16 MB L3.

### Save and load (Day 16, ADR 0016)

```cpp
index.save("sift.idx");                          // writes sift.idx.tmp, then renames it: never a half-written file
auto loaded = vsearch::HnswIndex::load("sift.idx");  // throws vsearch::FormatError on any problem
```

Format version 1: magic `89 56 53 48 0D 0A 1A 0A`, little-endian fixed-width fields (the layout is in
`hnsw_index.hpp`), FNV-1a checksum at the end. Load rejects wrong magic, unknown versions, truncation at any byte,
any single damaged byte, trailing bytes, counts too large for the file (checked before allocating), bad header
values, over-full lists, non-finite or unnormalised (cosine) vectors, and any graph that fails `check()`. A loaded
index continues the same random level stream, so load + add builds the same graph as never saving.
