# Restart note

- **Last state (14 Dec, Day 4 done):** `search_layer` (Algorithm 2) with tests; 45 tests. Gate B1 needs Days 5–6.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 5: flat NSW insertion (connect to M,
  reverse links, shrink over-full lists) and recall@10 on SIFT-small at several ef.
- **Open question:** when a neighbour's list overflows, shrink by distance only (simple) today; the heuristic is Day 11.
  Where should the shrink code live so the heuristic can replace it cleanly?
