# Restart note

- **Last state (20 Dec, Gate B4 passed):** fresh clones of `49409fa` on Windows (MinGW GCC 14.2: 131 / 131 with
  SIFT-small) and WSL (131 C++, 80 Python, ASan clean, plot byte-identical, compare recall 18 / 18); five CI jobs
  green. The first gate run found the official results git-ignored (fixed: `/results/`, `bench/results/`) and the
  ASan script failing in hnswlib's own allocation mismatch (one test runs with that check off). Evidence and the
  January retrospective: `docs/retrospective-b4.md`.
- **Next:** gate B5 (Sat 20 Feb, PLAN.md): SIFT-1M loads and builds; AVX2 distance with scalar fallback and a
  runtime CPU check, tested equal to scalar; SIFT-1M recall, QPS, build time and memory per vector recorded.
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** the 2.3–2.5× remainder against hnswlib; greedy descent untested at scale; ThreadSanitizer (B6); dedupe
  on insert; format v2; the ~20% whole-process effect on 200k; hnswlib's new[]/delete mismatch (check upstream).
  Run clang-format before committing.
