# Restart note

- **Last state (20 Dec, January session 7 done):** recall floor test (`tests/test_recall_floor.cpp`, ADR 0021) on
  all three compilers: integer-generated data, bit-identical everywhere (GitHub's GCC uses FMA by default; a float
  generator broke there), floors with per-ef margins from a seed sweep; 5 of 6 planted regressions caught. A Python
  CI job builds the module and runs pytest. 131 C++ tests (1 disabled), 79 Python; five CI jobs green.
- **Next (Sun 31 Jan, Gate B4):** gate run from a fresh clone (Windows C++ and WSL Python), ADRs, January
  retrospective, weekly review. See PLAN.md for the gate's checks.
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL.
- **Open:** the remaining 2.4× against hnswlib (B5 tests SIMD); greedy descent untested at scale; ThreadSanitizer
  (B6); dedupe on insert; format v2; the ~20% whole-process effect on 200k. Run clang-format before committing.
