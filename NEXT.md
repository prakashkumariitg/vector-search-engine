# Restart note

- **Last state (14 Dec, Day 2 done):** fvecs/ivecs loader + SIFT-small download script; 28 tests. Gate B1 needs
  Days 3–6.
- **Next command:** `./scripts/download_siftsmall.sh && cmake --build build && ctest --test-dir build`, then Day 3:
  `recall_at_k` and brute-force ground truth for SIFT-small, compared with the official file.
- **Open question:** if our brute force and the official ground truth differ, is every difference an exact tie in
  distance? (Decide how the test treats ties before writing it.)
