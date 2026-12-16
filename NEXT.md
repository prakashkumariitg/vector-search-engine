# Restart note

- **Last state (16 Dec, Day 15 done):** flat link layout (fixed slot per list, `std::span` views, `add_link` /
  `set_links`); 200k clustered set beyond L3 shows ≈ +20% search; SIFT-small ≈ +2%. 108 tests.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 16: binary save / load, with
  corrupt-file tests that cover rule 8 of the invariant checker.
- **Open:** prefetching neighbour vectors; dedupe on insert (duplicate islands). For memory-bound timing, use
  `scripts/make_clustered.py` and alternate binaries on a quiet machine.
