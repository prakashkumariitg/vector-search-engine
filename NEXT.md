# Restart note

- **Last state (14 Dec, Day 9 done):** `HnswIndex::search` (Algorithm 5) + `SearchStats`; 75 tests; bench
  `--index hnsw`. SIFT-small recall@10 0.909 / 0.997 at ef 10 / 40 (222 / 461 distances per query).
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 10: parameter sweep (M, efC, efSearch)
  on SIFT-small; recall-vs-QPS table, build time and memory per setting.
- **Open question:** ef 10 costs 222 distances but 77 µs, i.e. ~350 ns per distance vs ~125 ns in brute force.
  Where does the rest go: hashing in the visited set, heaps, cache misses on random vectors? Measure on Day 10.
