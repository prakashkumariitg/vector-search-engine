# Restart note

- **Last state (16 Dec, Day 18 done): Gate B-MVP passed** from a fresh clone of `0497e87` (0 warnings, 127/127 with
  data, CI green, save/load round trip identical, corrupt files rejected). Both speed items re-measured pinned:
  visited table 1.9-2.0x (held); flat layout +7-8% on 200k (Day 15's +20% corrected). HNSW rows now timed over
  101 passes. Retrospective in `docs/retrospective-b-mvp.md`.
- **Next command:** `cmake --build build && ctest --test-dir build`; then the buffer days (1-3 Jan) and January's
  gate B4: pybind11 module, Python harness, recall-vs-QPS against hnswlib with matched settings.
- **Open:** prefetching neighbour vectors; dedupe on insert; mmap loading / faster checksum (format v2); the
  whole-process ~20% effect on 200k; absolute QPS drifts +-20% between sessions (compare within one interleaved
  run). Measure only via `run_results.py` (pinned, interleaved, load sampled).
