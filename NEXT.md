# Restart note

- **Last state (16 Dec, Day 17 done):** README v0 (diagram, headline table with method, reproduce, known limits,
  how it's checked); full tables and method in `docs/results.md`; `scripts/run_results.py` runs every row 3 times
  as separate processes, interleaved, pinned to one CPU, load sampled. Headline: SIFT-small recall 0.980 at
  14,738 QPS (21× brute force); 200k recall 0.987 at 6,306 QPS (185×). Bench prints its build environment.
- **Next command:** `cmake --build build && ctest --test-dir build`, then Day 18: the B-MVP gate from a fresh clone
  (PLAN.md gate list) and the retrospective.
- **Open:** prefetching neighbour vectors; dedupe on insert; mmap loading / faster checksum (format v2); the one
  200k run ~20% faster at everything (page placement?). Measure only on a quiet machine, pinned
  (`run_results.py` does both); `--save-index` / `--load-index` skip the 150 s 200k build.
