# Restart note

- **Last state (14 Dec, Day 11 done):** heuristic neighbour selection (Algorithm 4), default, used for new links
  and trims; `--selection`, `--keep-pruned` and per-layer reachability in the bench; 85 tests.
  M = 8 ceiling and SIFT-small layer-1 islands gone; recall ≥ 0.98 at M = 16 for 35% fewer distances.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 12: the graph invariant checker
  (caps, no self/duplicate links, levels, entry point, reachability report), run after every build in tests.
- **Open:** does efConstruction still saturate at 100 with the heuristic? (Only efC 200 was measured today.)
  Re-time sweeps on a quiet machine at Gate B2.
