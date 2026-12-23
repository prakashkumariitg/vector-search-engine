# Restart note

- **Last state (20 Dec, February session 6, gate B6 part 3):** SIFT-1M vs hnswlib and FAISS done: Python
  `num_threads` (add_many / search_many), compare.py with FAISS, threads, latency, equal-recall table; configs
  `bench/compare_sift1m*.json`; results `docs/results/compare-sift1m-{1thread,16threads}`, plots in `docs/`.
  At equal recall: hnswlib 1.3–1.45× / FAISS 1.45–1.5× faster on one thread, 1.15× / 1.4× on 16. ADR 0026.
- **Gate B6 passed (20 Dec)** at `fb8a52c`: `docs/retrospective-b6.md`. The SIFT-small comparison re-run with
  AVX2: `docs/results/compare-siftsmall-avx2` (hnswlib 1.19–1.42×, was ~3×).
- **B7 session 1 (23 Dec): profile done.** `bench/profile_search.sh` -> `docs/results/profile-sift1m-20261223`,
  ADR 0027: IPC 0.46, 9,709 lines from RAM per query, distance 67% of time (~3/4 of it waiting for the vector's
  first line), visited table 12%, no software prefetch.
- **Next: B7 session 2, software prefetching in `search_layer`** (vectors and visited bytes of a candidate's
  neighbours before computing their distances). Predict first; measure with `bench/profile_search.sh` (counters) and
  `bench/compare.py` (QPS at equal recall).
- **Exact next command (WSL, repo root):** `bash bench/profile_search.sh docs/results/profile-sift1m-prefetch`
  after the change (results on disk, never `/tmp`: it is in memory in WSL); close Task Manager first.
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** why the AVX2 step is larger at 1M (memory-level parallelism hypothesis); brute recall 0.999 on the first
  1,000 queries (ties, by the sampled test; not checked per query); 3 unreachable layer-1 nodes; greedy descent at
  scale; dedupe on insert; format v2. Run clang-format before committing. SIFT-1M index: `data/sift/sift-m16-efc200.vsidx`.
