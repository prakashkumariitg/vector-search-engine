# Restart note

- **Last state (14 Dec, Day 7 done):** Gate B1 passed on a fresh clone (63 tests; NSW recall@10 0.936 at
  efSearch 40). Timings vary 2–15% between runs: quote medians with spread.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 8: HNSW insert (Algorithm 1) on
  `LayeredGraph` + `search_layer` + `LevelGenerator`.
- **Open question:** insert needs a per-layer `neighbours` function for `search_layer`. Pass a lambda that captures
  the layer, or give `LayeredGraph` a "view of one layer"? Decide on Day 8.
