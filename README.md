# Vector search engine (HNSW, C++)

An approximate nearest-neighbour search library in C++20, built around an HNSW graph index and measured
against exact brute-force search.

> Status: **skeleton** (14 Dec 2026): build, tests and CI on GCC, Clang (ASan + UBSan) and MSVC. Distance
> functions only.

## Plan

1. **Brute-force exact search**: the ground truth every result is checked against.
2. **HNSW insert and search**: layered graph, neighbour selection heuristic, `M` / `ef_construction` / `ef_search`.
3. **Recall@10 vs brute force** on SIFT1M, plus queries per second and build time; recall vs speed curves.
4. **Speed**: SIMD distances, memory layout, concurrent search.
5. **Integration (later):** a small service behind the AI agent's `VectorIndex` interface, in place of pgvector.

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
