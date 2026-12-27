# 5. One generic beam search (search_layer) for every graph layer

Date: 17 Dec 2026 (done 14 Dec) · Status: accepted

**Later changes** (the decision below is kept as it was made): [ADR 0010](0010-visited-table-memory-and-sweep.md)
replaced the hash set with the visited table; [ADR 0028](0028-prefetching.md) added prefetching: the new neighbours'
vectors are requested before any distance; [ADR 0033](0033-tombstone-deletes.md) added an accept filter for deletes:
rejected nodes are walked but not returned, and the search stops early only with ef accepted results.

## Context

Every graph index here (flat NSW now, each HNSW layer later, insertion and search alike) needs the same routine:
paper Algorithm 2, SEARCH-LAYER. Greedy routing (keep one node) stops in local minima; a beam of ef nodes gets
around them at the cost of more distance computations.

## Decision

- **One function template**, `search_layer(entry_points, ef, neighbours, distance)`. It takes "a node's links"
  and "a node's distance to the query" as callables, so it doesn't care how links are stored. The memory layout
  can change later (Day 15) without touching the algorithm.
- Two heaps: `candidates` (min-heap, closest unexpanded first) and `results` (max-heap of the ef best, worst on
  top). **Stop when the closest candidate is worse than the worst result.**
- **One ordering everywhere:** `closer()` (distance, then id) moved to `types.hpp`; brute force uses it too, so
  graph and exact results compare exactly.
- **`visited` is a hash set for now.** Simplest to get right; the generation-counter array is the planned,
  measured speed-up (Day 15).

## Consequences

- Tests: the lesson's trap graph (ef = 1 stuck at a dead end, ef = 2 escapes), a chain, ef ≥ n equals brute force
  exactly on a connected graph, recall@10 rising with ef on a 2,000-node kNN graph (0.825 / 0.939 / 0.98 / 1.0 at
  ef 10 / 20 / 40 / 80), each distance computed at most once, ef = 10 examines 260 of 2,000 nodes.
- Planted bugs: no stopping rule, no visited check, no eviction, candidates worst-first: each caught.
- Removing the "must beat the worst result" check when *adding* a node changed **no result** in 800 query × ef
  runs, but made 4× more heap pushes (369k vs 91k). The bar only tightens, so a node that fails it would hit the
  stopping rule anyway: the check is an efficiency guard, not a correctness one. No test can (or should) fail
  for it; it's documented here instead.
