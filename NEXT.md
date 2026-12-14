# Restart note

- **Last state (14 Dec, Day 3 done):** recall@k, brute force matches the official ground truth (18 tie swaps),
  `vsearch_bench`; 36 tests. Gate B1 needs Days 4–6.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 4: `search_layer` (paper Algorithm 2)
  on a graph we build by hand.
- **Open question:** search_layer needs "visited": a hash set for now, or the generation-counter array right away?
