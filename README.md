# Vector search engine (HNSW, C++)

An approximate nearest-neighbour search library in C++20, built around an HNSW graph index and measured
against exact brute-force search.

> Status: **exact search, dataset loading and measurement done**: brute force reproduces SIFT-small's official
> ground truth; recall@k and a benchmark tool; graph beam search (`search_layer`). CI on GCC, Clang (ASan + UBSan)
> and MSVC. Next: building the graph (NSW insertion), then layers (HNSW).

## Results so far

Hardware: AMD Ryzen 7 7435HS, single thread, Release (GCC 14, -O3). SIFT-small: 10,000 × 128, 100 queries.

| What | Result |
|---|---|
| Brute force vs the official ground truth (top-100, 100 queries) | same distance at all 10,000 ranks; 18 ids differ, all exact ties; recall@10 = 1.0 |
| Brute force speed | 1,232 µs/query (811 QPS), median of 7 passes |
| Graph beam search, 2,000-node kNN graph (16 dims, test data) | recall@10 0.825 / 0.939 / 0.98 / 1.0 at ef 10 / 20 / 40 / 80; ef = 10 examines 260 of 2,000 nodes |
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

## Benchmark

```sh
./build/vsearch_bench                       # SIFT-small, k = 10, 5 timed passes
./build/vsearch_bench --k 100 --repeats 7 --save-truth our_truth.ivecs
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
