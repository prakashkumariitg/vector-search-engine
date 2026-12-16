# Restart note

- **Last state (16 Dec, buffer days done):** Gate B-MVP passed and re-run on the tidied commit (`5ba5fa7`: fresh
  clone, 0 warnings, 128/128 with data, round trip identical, corrupt files rejected). Tidy: all C++ formatted
  (limit 120) and checked in CI (clang-format 19.1.7 pinned); README example is `examples/quickstart.cpp`, run as a
  test; superseded ADRs marked; weekly reviews for weeks 1-2 written.
- **Next command:** `cmake --build build && ctest --test-dir build`; then January, gate B4 (31 Jan): pybind11 module
  with zero-copy numpy, Python harness, recall-vs-QPS against hnswlib (matched settings), recall floor in CI.
- **Open:** prefetching neighbour vectors; dedupe on insert; mmap loading / faster checksum (format v2); the
  whole-process ~20% effect on 200k. Measure only via `run_results.py`. Run clang-format before committing.
