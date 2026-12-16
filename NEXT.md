# Restart note

- **Last state (16 Dec, January session 1 done):** Python side lives in WSL2 Ubuntu (ADR 0018).
  `scripts/setup_wsl.sh` verified: 0 warnings, 128/128, hnswlib 0.8.0 works; planted failures exit non-zero.
- **Next (session 2, bindings):** in WSL, `cd ~/vector-search-engine && git pull && bash scripts/setup_wsl.sh`.
  Then pybind11 module `vsearch`: `Index(dim, metric, m, ef_construction, seed)`, `add(ids, vectors)`,
  `search(queries, k, ef) -> (ids int64 [nq,k], distances float32 [nq,k])`, ValueError on wrong dtype / shape;
  CMake option `VSEARCH_BUILD_PYTHON`; pytest. Results must equal the C++ index's.
- **From Windows:** call WSL with `wsl.exe -d Ubuntu --exec bash FILE` (`wsl.exe -- bash -c '...'` re-expands `$`).
- **Open:** prefetching; dedupe on insert; mmap loading / faster checksum (format v2); the ~20% whole-process
  effect on 200k. Measure via `run_results.py` only. Run clang-format before committing.
