# Restart note

- **Last state (14 Dec, Day 5 done):** flat `NswIndex` + `vsearch_bench --index nsw`; SIFT-small recall@10 0.936
  at 203 µs (efSearch 40); 53 tests. Gate B1 needs Day 6 (levels).
- **Next command:** `cmake --build build && ./build/vsearch_bench --index nsw`, then Day 6: random level generator
  (mL = 1/ln M) and the multi-layer structure.
- **Open question:** orphaned nodes: does HNSW (layers + heuristic) remove them on inner product, or only reduce them?
  Measure, don't assume.
