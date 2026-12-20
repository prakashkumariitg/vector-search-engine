# Restart note

- **Last state (20 Dec, February session 5, gate B6 part 2):** parallel build done: `add_many` (allocate first,
  striped list locks, entry-point lock; one thread byte-identical to `add`), 6 tests incl. a crowded-graph stress
  test, 5 planted bugs, bench `--build-threads`, `scripts/build_scaling.py`. SIFT-1M: 83 s on 16 threads (7.8×),
  recall −0.0004, locks +8% on one thread. ADR 0025; results `docs/results/build-threads-20261220`.
- **Next: gate B6 part 3, the comparison:** hnswlib and FAISS IndexHNSWFlat on SIFT-1M in WSL, same threads, same
  sweep, warm cache, configs committed; our side through Python (`add_many` in the bindings, GIL released); a
  recall-QPS Pareto plot; p50 / p99. Then the gate run.
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** why the AVX2 step is larger at 1M (memory-level parallelism hypothesis); brute recall 0.999 on the first
  1,000 queries (ties, by the sampled test; not checked per query); 3 unreachable layer-1 nodes; greedy descent at
  scale; dedupe on insert; format v2. Run clang-format before committing. SIFT-1M index: `data/sift/sift-m16-efc200.vsidx`.
