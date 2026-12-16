# 13. Cosine by normalising; edge cases; inner product's orphans explained

Date: 26 Dec 2026 (done 16 Dec) · Status: accepted

## Context

Day 12's checker showed raw inner product leaves nodes unreachable even with the heuristic (58 of 1,500 random
vectors; L2 0). Inner product isn't a distance: a vector need not be its own nearest, and a long vector "beats"
everything in its direction. Embedding search usually wants cosine.

## Decision

- **`Metric::kCosine`** in all three indexes: vectors and queries are normalised to length 1 on the way in
  (one helper, `detail::prepare`), stored normalised; distance = 1 − â·b̂, in [0, 2], = ‖â − b̂‖² / 2, so ranking
  equals L2 ranking on the normalised vectors. Length summed in double (huge finite values don't overflow).
  **The zero vector is rejected** for cosine: it has no direction (normalising would give NaN).
- **Raw inner product stays** (some models want it, e.g. maximum inner product search), documented as weaker.
- **Edge cases tested** under ASan + UBSan: empty index; k > n; duplicates; all-identical data; search between
  inserts (exact at every step, all metrics); 1-D data.

## Measured

- **Why inner product orphans nodes:** on the 1,500 random vectors, **all 58** unreachable nodes (heuristic) are
  in the shorter half by length, median at the 9th length percentile; the 20 most-linked nodes average the 98th
  percentile (in-degree up to 82, median node 5). Simple selection: all 115 in the shorter half. Long vectors win
  every comparison and become hubs; short vectors lose their incoming links. Cosine on the same data: **0**.
- A stored vector is not its own top-1 for **176 of 300** under inner product; 0 under cosine.

## Known limit: duplicate groups at the layer-0 cap form islands

300 vectors, M = 4 (layer-0 cap 8), each distinct vector repeated c times: unreachable layer-0 nodes are 0 for
c = 1, 2, 4 and ~291 for c = 8, 16, 300. A group of identical vectors at least as large as the cap fills each copy's
list with the other copies at distance 0 (they are always the closest candidates), so every link leaving the group
is trimmed. Not a selection problem: both rules give the same counts. The graph stays valid and search still
returns the smallest ids among reachable copies. **Fix when needed:** store one node per distinct vector and map
many ids to it (dedupe on insert). Pinned by a test that fails if the behaviour changes.

## Consequences

- Planted bugs caught: cosine distance as −ip (same ranking, wrong values), no zero check, query not normalised
  (HNSW, NSW), stored vector not normalised, length summed in float (survived until a huge-value test was added).
- The bench tool stays L2: SIFT ground truth is L2.
