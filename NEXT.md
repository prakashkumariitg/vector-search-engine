# Restart note

- **Last state (14 Dec, Day 10 done):** `VisitedTable` (search 1.8× faster), exact link capacities + `reserve`
  (memory −34%), `memory()`, bench sweep over M × efC; 80 tests.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 11: the neighbour-selection heuristic
  (Algorithm 4).
- **Targets for the heuristic, measured with simple selection:** M = 8 recall ceiling 0.939 (661 unreachable
  layer-0 nodes); SIFT-small layer-1 islands 317 + 289 at M = 16. Both should go away.
- **Open:** re-time the sweep on a quiet machine before Gate B2 (today's ran at 100% CPU load).
