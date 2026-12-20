# Restart note

- **Last state (20 Dec, January session 6 done):** README "Against hnswlib" with `docs/compare-siftsmall.png`
  (`bench/plot.py` from the committed run in `docs/results/compare-siftsmall`), ADR 0020. hnswlib ≈3× our QPS at
  equal recall in WSL2; AVX explains ~1.25× of it (no-AVX hnswlib still 2.3–2.5× faster). Pinning doesn't cut WSL2
  noise (`docs/results/wsl2-spread`); config now 5 runs, order rotating. 79 pytest tests.
- **Next (session 7, Wed 27 Jan):** recall floor test (fixed-seed clustered data, floor = measured − margin) on all
  three toolchains, and a CI job that builds the Python module and runs pytest on Linux.
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; for the comparison also
  `bash bench/install_hnswlib_nonative.sh` once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before
  running in WSL: the WSL clone pulls from the Windows repo.
- **Open:** what the remaining 2.4× is (SSE, layout, prefetch: B5 tests SIMD); ThreadSanitizer for the race plants
  (B6); dedupe on insert; mmap loading / faster checksum (format v2); the ~20% whole-process effect on 200k.
  Run clang-format before committing.
