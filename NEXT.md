# Restart note

- **Last state (14 Dec):** Gate B0 passed: skeleton, CI on 3 toolchains, `BruteForceIndex` with 14 tests.
- **Next command:** `cmake --build build && ctest --test-dir build`, then start Day 2: the fvecs/ivecs loader and
  the SIFT-small download script.
- **Open question:** a truncated fvecs file: throw on the first short row, or read the whole rows and report how
  many bytes were left over?
