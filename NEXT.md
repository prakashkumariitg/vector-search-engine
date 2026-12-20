# Restart note

- **Last state (20 Dec, February session 1 toward gate B5):** SIFT-1M downloaded (`scripts/download_sift1m.sh`,
  SHA-256 recorded), checked (`tests/test_sift1m.cpp`: shape, values, brute force = official ground truth on 100
  sampled queries), built in 1,147 s (M 16, efC 200), 706 B/vector, recall 0.974 at ef 80 / 1,867 QPS (scalar,
  Windows, one run). Saved to `data/sift/sift-m16-efc200.vsidx` (588 MiB, loads in 2.5 s: use it, don't rebuild).
  `save` now reserves its buffer (−428 MiB peak); the referee tests check ties. ADR 0022. 133 C++ tests, 80 Python.
- **Next (gate B5, 20 Feb):** AVX2 L2 / inner-product kernels behind a scalar fallback and a runtime CPU check,
  tested equal to scalar (say how: tolerance or same summation order); then SIFT-1M recall, QPS, build time and
  memory under the full method (several interleaved runs), SIFT-small and SIFT-1M before / after. Prediction to
  test: AVX2 helps SIFT-small more than SIFT-1M (352 vs 202 ns per distance: memory-bound share).
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** the 2.3–2.5× remainder against hnswlib; 3 unreachable layer-1 nodes on SIFT-1M (layer 0: 0); greedy
  descent untested at scale; ThreadSanitizer (B6); dedupe on insert; format v2; the ~20% whole-process effect on
  200k. Run clang-format before committing.
