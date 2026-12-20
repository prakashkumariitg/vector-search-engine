# Restart note

- **Last state (20 Dec, January session 5 done):** `bench/compare.py` (settings in `bench/compare_config.json`)
  compares vsearch with hnswlib 0.8.0: matched M 16 / efC 200, one thread each (recorded and tested), pinned,
  the same batch call, 1 s intervals, 3 interleaved runs. First SIFT-small run (WSL2): equal recall, hnswlib about
  3x the QPS (ef 10: 60.5k vs 19.4k); hnswlib is built with -march=native (SIMD), ours without. 72 pytest tests.
- **Next (session 6, Sat 23 Jan):** `bench/plot.py` (recall vs QPS, log axis), README "Against hnswlib", ADR 0020.
  First look at the run-to-run spread in WSL2 (up to ~30%, vs ~2% pinned on Windows): taskset pins a virtual
  CPU, not a physical core. Try more runs, or unpinned vs pinned, before reading the plot.
- **From Windows:** `wsl.exe -d Ubuntu --exec bash FILE` (`wsl.exe -- bash -c` re-expands `$`). Commit before
  running in WSL: the WSL clone pulls from the Windows repo. Results are in the WSL clone's `bench/results/`.
- **Open:** ThreadSanitizer for the race plants (B6); prefetching; dedupe on insert; mmap loading / faster checksum
  (format v2); the ~20% whole-process effect on 200k. Measure via `run_results.py` only. Run clang-format before
  committing.
