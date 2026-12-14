# 11. Heuristic neighbour selection (Algorithm 4) by default, for new links and trims

Date: 24 Dec 2026 (done 14 Dec) · Status: accepted

## Context

Simple selection (Algorithm 3, the m closest) left measured damage on SIFT-small: layer 1 split into two islands
(317 + 289, ADR 0008), and at M = 8, 661 layer-0 nodes were unreachable, capping recall@10 at 0.939 (ADR 0010).
The paper's Fig. 2 explains it: a node's m closest are all in its own cluster, so links between clusters are cut.

## Decision

- **`select_heuristic`** (paper Algorithm 4): candidates closest first; skip a candidate if some already-kept
  neighbour is **strictly** closer to it than the node is (ties keep it, as in hnswlib); stop at m. May return
  fewer than m. Costs up to |candidates| × m extra distance computations.
- **Used in both places:** choosing a new node's links and trimming over-full lists. A simple trim keeps the
  closest again and cuts exactly the long links the heuristic made.
- **`HnswParams::selection`**: `kHeuristic` (default, as in the paper and hnswlib) or `kSimple` (kept for
  comparison and the hand-worked examples). **`keep_pruned`** (the paper's keepPrunedConnections): fill up to m
  with skipped candidates; default **off** (hnswlib doesn't fill), chosen by the measurements below.
  `extendCandidates` not implemented (the paper finds it useful only for extremely clustered data).

## Consequences

Measured on SIFT-small (efConstruction 200; recall and distance counts are load-independent; the machine was at
~60% CPU, so build times are rough):

| | simple | heuristic | heuristic + keep_pruned |
|---|---|---|---|
| M = 8: unreachable layer-0 nodes; best recall@10 | 661; 0.938 (ceiling) | 0; 1.000 at ef 160 | 0; 1.000 |
| M = 16: unreachable layer-1 nodes | 294 (two islands) | 0 | 0 |
| M = 16, ef 10: recall (distances/query) | 0.909 (222) | 0.937 (204) | 0.948 (250) |
| M = 16, ef 20 | 0.957 (311) | 0.980 (302) | 0.985 (363) |
| M = 32, ef 40 | 0.989 (one trapped query) | 0.996 | 0.990 |
| layer-0 links per node, M = 16 | 25.8 | 17.3 | 26.9 |
| build s, M = 8 / 16 / 32 | 2.7 / 3.7 / 5.9 | 3.6 / 4.2 / 4.2 | 4.0 / 6.1 / 11.3 |

- At recall ≥ 0.98, M = 16 needs 302 distances per query instead of 461 (−35%). The cheapest setting reaching
  0.95 is heuristic M = 32 at ef 10 (230 distances; simple's best was 311).
- keep_pruned buys a little recall at a given ef but costs more work per unit of recall and doubles the M = 32
  build: off by default.
- Fewer links but the same memory: lists still reserve cap + 1 slots. The flat layout (later) turns this into
  savings.
- Two-cluster test (600 points, two clusters 100 apart): simple left nodes unreachable in 20 of 20 seeds (2 to
  354), the heuristic in 0 of 20. Judged by reachability, not by counting cross-cluster links: simple kept a few
  (from early inserts), often one-way or starting at unreachable nodes.
- On a 50-node graph, stored vectors find themselves at ef 1 in 50 of 50 (simple: 41).
- The tie convention survived a planted bug (random data almost never ties); a test with an exact tie pins it.
