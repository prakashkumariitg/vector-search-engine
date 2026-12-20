# Restart note

- **Last state (20 Dec, February session 2 toward gate B5):** AVX2 and scalar distance kernels, bit-identical by
  design (same 32-lane order, no FMA, `-ffp-contract=off`), picked at run time (CPUID + XGETBV);
  `VSEARCH_KERNEL=scalar` override, CI runs the suite both ways. Old loop -> AVX2: SIFT-small HNSW 2.55x, brute
  force 5.6x, SIFT-1M HNSW 1.82x (`docs/results/kernels-20261220`, `scripts/kernel_ab.py`). ADR 0023. 137 C++
  tests, 80 Python. SIFT-1M index saved at `data/sift/sift-m16-efc200.vsidx` (loads in 2.5 s).
- **Next (gate B5, 20 Feb, last item):** SIFT-1M recall, QPS, build time and memory per vector under the full
  method (several interleaved runs, pinned; a fresh build with AVX2 for build time); then the gate run. Also due:
  re-run the hnswlib comparison in WSL (ours now has AVX2; the README labels the old one).
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** why the AVX2 step is larger at 1M (memory-level parallelism hypothesis: needs counters); the remaining
  gap to hnswlib; 3 unreachable layer-1 nodes on SIFT-1M; greedy descent untested at scale; ThreadSanitizer (B6);
  dedupe on insert; format v2. Run clang-format before committing.
