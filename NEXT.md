# Restart note

- **Last state (20 Dec, January session 3 done):** module `vsearch` reads inputs in place (address test), returns
  numpy-owned results, releases the GIL in add / search. A reader-writer lock plus a writer turnstile replaces the
  GIL (ADR 0019, session 3 section). 42 pytest tests (11 s; 2 min under ASan via `scripts/test_python_asan.sh`).
  C++: 128 tests.
- **Next (session 4, parity):** `save` / `load` from Python, all 3 metrics, and recall equal to the C++ bench on
  SIFT-small. In WSL: `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`.
- **From Windows:** `wsl.exe -d Ubuntu --exec bash FILE` (`wsl.exe -- bash -c` re-expands `$`). Commit before
  running in WSL: the WSL clone pulls from the Windows repo.
- **Open:** ThreadSanitizer for the race plants (B6); prefetching; dedupe on insert; mmap loading / faster checksum
  (format v2); the ~20% whole-process effect on 200k. Measure via `run_results.py` only. Run clang-format before
  committing.
