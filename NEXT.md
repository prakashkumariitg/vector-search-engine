# Restart note

- **Last state (16 Dec, Day 14 done): Gate B2 passed** on a fresh clone of 08f8df8: recall@10 0.965 at
  efSearch 16 (M 16, efC 200), all invariants hold; ADR 0014 summarises the HNSW design. 106 tests.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 15: memory layout (flat link
  arrays) and the visited list.
- **Open:** a fully quiet re-timing (another process ran during the Gate B2 sweeps); dedupe on insert (duplicate
  islands); rule 8 tests with corrupt files (Day 16).
