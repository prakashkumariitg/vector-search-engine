# 6. Flat NSW: build the graph with its own search

Date: 18 Dec 2026 (done 14 Dec) · Status: accepted

**Later changes** (the decision below is kept as it was made): [ADR 0008](0008-hnsw-insert.md) replaced the flat graph
with HNSW; the flat NSW index stays for comparison (`vsearch_bench --index nsw`).

## Context

Day 4's beam search needs a graph. Linking every vector to its true nearest neighbours costs O(n²) brute force;
the graph must be built incrementally and cheaply, which is what NSW does and what HNSW extends with layers.

## Decision

- **Insert** = `search_layer` from the entry point with ef = efConstruction, link the new node to the **m closest**
  found, add the **reverse links**, and **shrink** any neighbour whose list exceeds **max_degree** (default 2m)
  back to its closest links. The first vector is the fixed entry point.
- Selection lives in `neighbour_selection.hpp` (`select_closest`, paper Algorithm 3) so the heuristic
  (Algorithm 4) can sit next to it and be swapped in.
- Nodes are numbered 0, 1, 2… in insertion order (compact, array indexes); user ids are mapped on the way out.
  Equal distances therefore come back in insertion order.
- Shared with brute force: input checks (`check_vector.hpp`) and `metric_distance`.

## Consequences

- **Reachability is not guaranteed.** Shrinking can remove every link that points *to* a node; it keeps its own
  links but no search can reach it. Measured: random 2,000 × 16, m = 8: L2 orphans 2 (0 with max_degree 4m);
  inner product orphans 61 (long vectors become hubs; short ones get crowded out). SIFT-small, m = 16: 0 of 10,000.
  The tests therefore require the structural invariants (degree cap, no self or duplicate links) always, count
  orphans, and check "ef ≥ n is exact" against brute force over the *reachable* nodes.
- SIFT-small (m = 16, efConstruction = 200, build 5.2 s, single thread): recall@10 0.802 / 0.877 / 0.936 / 0.970
  / 1.000 at efSearch 10 / 20 / 40 / 80 / 160, at 96 / 142 / 203 / 308 / 489 µs/query; brute force 1,283 µs.
- Planted bugs (no reverse links, no shrink, shrink keeps the farthest, node numbers returned as ids) each
  caught. "Keep the farthest" was caught only by the hand-worked example: random-data recall barely moved.
