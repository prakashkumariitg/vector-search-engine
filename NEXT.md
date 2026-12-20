# Restart note

- **Last state (20 Dec, January session 4 done):** Python `Index.save` / `Index.load` (the C++ format), and
  `python/vsearch_tools.py` (fvecs / ivecs, recall@k). On SIFT-small Python equals the C++ bench: recall@10 at
  ef 10 / 20 / 40, answers per query, and byte-identical saved files (ADR 0019, session 4). 66 pytest tests
  (about 30 s); C++: 128 tests.
- **Next (session 5, Wed 20 Jan):** the fair harness `bench/compare.py` against hnswlib (same data, same
  M / efConstruction, one thread, interleaved runs). In WSL: `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`.
- **From Windows:** `wsl.exe -d Ubuntu --exec bash FILE` (`wsl.exe -- bash -c` re-expands `$`). Commit before
  running in WSL: the WSL clone pulls from the Windows repo.
- **Open:** ThreadSanitizer for the race plants (B6); prefetching; dedupe on insert; mmap loading / faster checksum
  (format v2); the ~20% whole-process effect on 200k. Measure via `run_results.py` only. Run clang-format before
  committing.
