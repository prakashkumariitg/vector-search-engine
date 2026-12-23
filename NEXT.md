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
- **B7 session 2 (23 Dec): prefetching done.** ADR 0028: two passes in `search_layer`, 8 lines per vector by
  default; SIFT-1M 1.31–1.42× faster, IPC 0.75, RAM lines −67%; hnswlib now 1.02–1.07× faster, FAISS 1.00–1.08×.
  Results: `docs/results/prefetch-ab-20261223`, `profile-sift1m-prefetch8`, `compare-sift1m-1thread-prefetch`.
- **Next: B7 session 3 (PLAN.md row B7):** the README's "why we are X% below hnswlib" section from the evidence
  (what is left: visited marks 19%, neighbour lists 14%); optionally the 16-thread comparison with prefetching and
  prefetching in the build; then the gate B7 run.
- **Exact next command (WSL, repo root):** `python bench/compare.py --config bench/compare_sift1m_16threads.json --out ~/prof/cmp16`
  (results on disk, never `/tmp`); close Task Manager first.
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** why the AVX2 step is larger at 1M (memory-level parallelism hypothesis); brute recall 0.999 on the first
  1,000 queries (ties, by the sampled test; not checked per query); 3 unreachable layer-1 nodes; greedy descent at
  scale; dedupe on insert; format v2. Run clang-format before committing. SIFT-1M index: `data/sift/sift-m16-efc200.vsidx`.
