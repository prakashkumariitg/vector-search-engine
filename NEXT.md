# Restart note

- **Last state (20 Dec, February session 6, gate B6 part 3):** SIFT-1M vs hnswlib and FAISS done: Python
  `num_threads` (add_many / search_many), compare.py with FAISS, threads, latency, equal-recall table; configs
  `bench/compare_sift1m*.json`; results `docs/results/compare-sift1m-{1thread,16threads}`, plots in `docs/`.
  At equal recall: hnswlib 1.3–1.45× / FAISS 1.45–1.5× faster on one thread, 1.15× / 1.4× on 16. ADR 0026.
- **Next: the gate B6 run (PLAN.md row B6):** fresh clones (Windows + WSL), the suite incl. TSan, the comparison
  reproduced in short form from the clone, CI green, retrospective notes (`docs/retrospective-b6.md`), journal.
  B6 is the minimum version and safe stopping point.
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** why the AVX2 step is larger at 1M (memory-level parallelism hypothesis); brute recall 0.999 on the first
  1,000 queries (ties, by the sampled test; not checked per query); 3 unreachable layer-1 nodes; greedy descent at
  scale; dedupe on insert; format v2. Run clang-format before committing. SIFT-1M index: `data/sift/sift-m16-efc200.vsidx`.
