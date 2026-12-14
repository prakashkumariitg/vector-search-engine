# Restart note

- **Last state (14 Dec, Day 6 done):** `LevelGenerator` (same levels on every compiler, checked in CI) and
  `LayeredGraph`; 63 tests. Gate B1 work complete; Day 7 is the review.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 7 (Gate B1 review), then Day 8:
  HNSW insert (Algorithm 1) on top of `LayeredGraph` + `search_layer`.
- **Open question:** insert needs a per-layer `neighbours` function for `search_layer`. Pass a lambda that captures
  the layer, or give `LayeredGraph` a "view of one layer"? Decide on Day 8.
