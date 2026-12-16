# Restart note

- **Last state (16 Dec, Day 12 done):** `check_graph` / `HnswIndex::check()` (8 rules + unreachable per layer),
  run after every build in the tests; 94 tests.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 13: edge cases; inner product and
  cosine.
- **Open, for Day 13:** inner product leaves nodes unreachable even with the heuristic (58 of 1,500 random
  vectors; L2 0). Why, and does normalising (cosine) or a different rule fix it?
- **Open, for Day 16:** test rule 8 (index tables) with corrupt files. Re-time sweeps quietly at Gate B2; check
  whether efConstruction still saturates with the heuristic.
