# Vector search engine (HNSW, C++)

An approximate nearest-neighbour search library in C++20, built around an HNSW graph index and measured
against exact brute-force search.

> Status: **exact search, dataset loading and measurement done**: brute force reproduces SIFT-small's official
> ground truth; recall@k and a benchmark tool; graph beam search; a flat NSW graph index; **HNSW insert and
> search** with heuristic neighbour selection; parameter sweeps; a graph invariant checker run after every build in
> the tests; L2, inner product and cosine; edge cases (empty, k > n, duplicates, search between inserts).
> CI on GCC, Clang (ASan + UBSan) and MSVC. **Gate B2 passed** (16 Dec): recall@10 0.965 at efSearch 16 on
> SIFT-small. Flat link layout (Day 15). **Save and load** (Day 16): a versioned, checksummed binary format; every
> load is checked field by field and by all 8 invariant rules. Next: the results write-up and the MVP gate.

## Results so far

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

## Plan

1. ~~**Brute-force exact search**~~ (done): the ground truth every result is checked against.
2. ~~**HNSW insert and search**~~ (done, Gate B2): layered graph, neighbour selection heuristic, `M` / `ef_construction` / `ef_search`.
3. **Recall@10 vs brute force** on SIFT1M, plus queries per second and build time; recall vs speed curves.
4. **Speed**: SIMD distances, memory layout, concurrent search.
5. **Integration (later):** a small service behind the AI agent's `VectorIndex` interface, in place of pgvector.

## Usage

```cpp
#include "vsearch/brute_force_index.hpp"

vsearch::BruteForceIndex index(/*dim=*/3, vsearch::Metric::kL2);
index.add(1, std::vector<float>{0.1f, 0.2f, 0.3f});
index.add(2, std::vector<float>{0.9f, 0.8f, 0.7f});
auto hits = index.search(std::vector<float>{0.0f, 0.2f, 0.3f}, /*k=*/1);  // hits[0].id == 1
```

Smaller `distance` is always closer: squared L2, or the negated inner product.

## Data

```sh
./scripts/download_siftsmall.sh     # SIFT-small (5 MB) into data/siftsmall/, verified by SHA-256
```

`data/` is git-ignored. Tests that need the real dataset are skipped when it isn't there.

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

## Benchmark

```sh
./build/vsearch_bench                       # SIFT-small, k = 10, 5 timed passes
./build/vsearch_bench --k 100 --repeats 7 --save-truth our_truth.ivecs
./build/vsearch_bench --index hnsw --m 8,16,32 --efc 200 --selection simple   # compare with the default heuristic
./build/vsearch_bench --index nsw --m 16 --efc 200 --ef 10,20,40,80,160
./build/vsearch_bench --index hnsw --save-index sift.idx    # build once and save ...
./build/vsearch_bench --index hnsw --load-index sift.idx    # ... then load instead of building
```

## Build and test

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

With sanitizers (GCC/Clang): add `-DVSEARCH_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug`.

## Structure

| Path | What it holds |
|---|---|
| `include/vsearch/` | Public headers |
| `src/` | Implementation |
| `tests/` | GoogleTest tests |
| `docs/decisions/` | Design decisions (ADRs) |
