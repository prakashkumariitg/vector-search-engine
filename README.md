# Vector search engine (HNSW, C++)

An approximate nearest-neighbour search library in C++20, built around an HNSW graph index and measured
against exact brute-force search.

> Status: **brute-force search and dataset loading done**: `BruteForceIndex` (L2, inner product) checked against a
> full sort; a strict fvecs/ivecs loader checked on SIFT-small. CI on GCC, Clang (ASan + UBSan) and MSVC. Next: recall@k.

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
