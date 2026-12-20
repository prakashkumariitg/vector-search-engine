# Restart note

- **Last state (20 Dec, Gate B5 passed):** fresh clones of `4ee0d61`: Windows (both datasets via the scripts, 137 /
  137 with AVX2 and forced scalar, SIFT-1M built / saved / loaded with recall and distances identical to the
  committed results) and WSL (137 C++, 80 Python, ASan clean, plot byte-identical, compare recall 18 / 18). Clone's
  SIFT-1M build 695 s pinned vs recorded 576 (+21%; search not slower; cause not established). Evidence and notes:
  `docs/retrospective-b5.md`.
- **Next: gate B6 (28 Mar, PLAN.md):** parallel build with per-node locks and concurrent search; ThreadSanitizer in
  CI; fair SIFT-1M benchmark against hnswlib and FAISS IndexHNSWFlat (same threads, same sweep, warm cache, configs
  committed); recall-QPS Pareto plot, p50 / p99. The minimum version and safe stopping point. No day-by-day plan
  exists for it yet.
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** why the AVX2 step is larger at 1M (memory-level parallelism hypothesis); brute recall 0.999 on the first
  1,000 queries (ties, by the sampled test; not checked per query); 3 unreachable layer-1 nodes; greedy descent at
  scale; dedupe on insert; format v2. Run clang-format before committing. SIFT-1M index: `data/sift/sift-m16-efc200.vsidx`.
