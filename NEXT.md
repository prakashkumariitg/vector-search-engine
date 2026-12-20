# Restart note

- **Last state (20 Dec, February session 4, gate B6 part 1):** concurrent search done: `search_many`, a pool of
  visited tables in place of `thread_local` (MinGW crashed on thread exit; ADR 0024), concurrency tests, TSan CMake
  option and CI job, bench `--threads` and p50 / p99 latency lines, `scripts/thread_scaling.py`. SIFT-1M: 8.0× on
  16 threads at ef 80 (22,902 QPS), p50 341 / p99 653 µs. Results: `docs/results/threads-20261220`.
- **Next: parallel build (gate B6 part 2):** insert from several threads with per-node locks (hnswlib style: a
  lock per node's link list, a global lock for the entry point / max level), TSan-clean; recall and the invariant
  checker against the single-threaded build (not bit-identical: insertion order changes); build time by threads
  under the full method. Then hnswlib + FAISS on SIFT-1M, the Pareto plot, and the gate.
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** why the AVX2 step is larger at 1M (memory-level parallelism hypothesis); brute recall 0.999 on the first
  1,000 queries (ties, by the sampled test; not checked per query); 3 unreachable layer-1 nodes; greedy descent at
  scale; dedupe on insert; format v2. Run clang-format before committing. SIFT-1M index: `data/sift/sift-m16-efc200.vsidx`.
