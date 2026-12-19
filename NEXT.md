# Restart note

- **Last state (19 Dec, January session 2 done):** Python module `vsearch` (pybind11 3.1.0, ADR 0019) built in WSL
  with `-DVSEARCH_BUILD_PYTHON=ON`: 24 pytest tests, bit-for-bit equal to `tools/reference_search.cpp`; 9 planted
  binding bugs caught. C++: 128 tests.
- **Next (session 3, zero-copy):** in WSL, `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`. Then prove no
  copy (address C++ sees == `arr.ctypes.data`), `py::gil_scoped_release` in add / search, results owned by numpy.
- **From Windows:** `wsl.exe -d Ubuntu --exec bash FILE` (`wsl.exe -- bash -c` re-expands `$`).
- **Open:** prefetching; dedupe on insert; mmap loading / faster checksum (format v2); the ~20% whole-process
  effect on 200k. Measure via `run_results.py` only. Run clang-format before committing.
