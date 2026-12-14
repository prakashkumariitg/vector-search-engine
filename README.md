# Vector search engine (HNSW, C++)

An approximate nearest-neighbour search library in C++20, built around an HNSW graph index and measured
against exact brute-force search.

> Status: **exact search, dataset loading and measurement done**: brute force reproduces SIFT-small's official
> ground truth; recall@k and a benchmark tool; graph beam search; a flat NSW graph index; **HNSW insert and
> search**. CI on GCC, Clang (ASan + UBSan) and MSVC. Next: parameter sweep, then the neighbour-selection heuristic.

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
| Why that slow | one float accumulator: each add waits for the last. 4 accumulators: 3.4× faster (scratch test). SIMD comes at gate B5 |

## Plan

1. ~~**Brute-force exact search**~~ (done): the ground truth every result is checked against.
2. **HNSW insert and search**: layered graph, neighbour selection heuristic, `M` / `ef_construction` / `ef_search`.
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

### HNSW, SIFT-small, recall@10 (m = 16, efConstruction = 200, simple neighbour selection)

| efSearch | recall@10 | µs/query | QPS | distances/query |
|---|---|---|---|---|
| 10 | 0.909 | 77 | 12,979 | 222 |
| 20 | 0.957 | 107 | 9,370 | 311 |
| 40 | 0.997 | 173 | 5,785 | 461 |
| 80 | 1.000 | 281 | 3,565 | 704 |
| 160 | 1.000 | 477 | 2,097 | 1,077 |

Median of 7 passes. Distances/query are exact and repeat run to run; µs vary (one run showed 835 µs at ef 160,
re-runs 459–488). Higher recall than flat NSW at every efSearch (0.909 vs 0.802 at 10, 0.997 vs 0.936 at 40).
Brute force computes 10,000 distances per query.

Layer 1 of this graph has an island (Day 8). 66 queries whose region lies in it: recall@10 0.901 vs 0.924 for the
other 34 at ef 10, 0.995 vs 1.000 at ef 40. A build without the island (upper cap 24) gives the same overall
recall (0.909 at ef 10): at 10,000 vectors layer 0 makes up for it. To re-check at 1M vectors.

## Benchmark

```sh
./build/vsearch_bench                       # SIFT-small, k = 10, 5 timed passes
./build/vsearch_bench --k 100 --repeats 7 --save-truth our_truth.ivecs
./build/vsearch_bench --index nsw --m 16 --efc 200 --ef 10,20,40,80,160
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
