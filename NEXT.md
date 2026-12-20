# Restart note

- **Last state (20 Dec, February session 3: gate B5's items all done):** SIFT-1M under the full method
  (`run_results.py --only sift1m_brute,sift1m_hnsw`, 3 pinned interleaved runs, AVX2): build 576 s, 706 B/vector,
  peak 1.25 GB; recall@10 0.974 at ef 80 / 3,511 QPS = 116x brute force (30.3 QPS on the first 1,000 queries);
  `docs/results/sift1m-20261220`, ADR 0022 update. Bench `--queries N`. 137 C++ tests, 80 Python.
- **Next: the gate B5 run** (PLAN.md row B5): fresh clone, Windows build + tests (with SIFT-small and SIFT-1M
  downloaded by the scripts), the AVX2 / scalar suite both ways, CI green, retrospective notes, journal. Then B6
  (28 Mar): parallel build with per-node locks, concurrent search, ThreadSanitizer in CI, SIFT-1M benchmark against
  hnswlib and FAISS IndexHNSWFlat (re-run the comparison with our AVX2 kernel there).
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** why the AVX2 step is larger at 1M (memory-level parallelism hypothesis); brute recall 0.999 on the first
  1,000 queries (ties, by the sampled test; not checked per query); 3 unreachable layer-1 nodes; greedy descent at
  scale; dedupe on insert; format v2. Run clang-format before committing. SIFT-1M index: `data/sift/sift-m16-efc200.vsidx`.
