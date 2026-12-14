# Restart note

- **Last state (14 Dec, Day 8 done):** `HnswIndex::add` (Algorithm 1); 68 tests. SIFT-small build 4.7 s. Layer 1
  splits into two islands (317 + 289) with simple selection: measured, explained, fix is Day 11.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 9: HNSW search (Algorithm 5) and
  recall vs brute force; add `--index hnsw` to the bench.
- **Open question:** does the layer-1 island hurt recall at layer 0, or does efSearch recover it? Measure queries
  whose true neighbours are in the island separately.
