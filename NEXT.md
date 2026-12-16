# Restart note

- **Last state (16 Dec, Day 16 done):** binary save / load (format v1: magic, version, little-endian fixed-width
  fields, FNV-1a checksum; atomic save via .tmp + rename). Every load checks sizes before allocating, then all 8
  invariant rules; rule 8 finally tested (duplicate id in a file). Load 0.45 s vs build 138 s on the 200k set.
  Checker rule 3 now sorts a reused copy (was a hash set per list: half the load time). 127 tests.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 17: results write-up (hardware,
  build type, settings, repeats and spread), README v0 results table, then Day 18 B-MVP gate.
- **Open:** prefetching neighbour vectors; dedupe on insert (duplicate islands); faster checksum or mmap loading
  (format v2). For memory-bound timing, use `scripts/make_clustered.py` and alternate binaries on a quiet machine;
  `vsearch_bench --save-index` / `--load-index` skip the 138 s 200k build.
