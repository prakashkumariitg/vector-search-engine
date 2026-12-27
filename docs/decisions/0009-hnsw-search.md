# 9. HNSW search (Algorithm 5); distance computations as the work measure

Date: 22 Dec 2026 (done 14 Dec) · Status: accepted

**Later changes** (the decision below is kept as it was made): [ADR 0024](0024-concurrent-search.md) added
`search_many` on several threads; [ADR 0028](0028-prefetching.md) added prefetching;
[ADR 0031](0031-quantized-graph-search.md) added search on int8 codes with re-ranking;
[ADR 0033](0033-tombstone-deletes.md) made deleted nodes never returned.

## Context

Insertion (ADR 0008) builds the layered graph. Search walks it.

## Decision

- **`HnswIndex::search(query, k, ef, stats)`** = paper Algorithm 5: greedy (ef = 1) from the entry point down to
  layer 1, then one beam of width **max(ef, k)** on layer 0; top k, user ids, closest first, ties in insertion order.
- The greedy descent is one helper, `greedy_descent`, used by both insert (phase 1) and search: written once.
- **`SearchStats::distance_computations`** (optional pointer, default none): the work done, exact and repeatable,
  unlike time. The bench prints it next to µs/query.
- `vsearch_bench --index hnsw`.

## Consequences

- The lesson's trace (query 11 on the 6-node example: C → E → F, then B, D) is reproduced, including the exact
  count of 11 distance computations. With ef ≥ n the results equal brute force exactly (L2 and inner product).
- Four planted bugs caught. Two (no greedy descent; descent stopping one layer early) are caught **only** by the
  distance-count test: the descent saves work and doesn't change answers on small graphs. Counting work is
  what makes those bugs visible. (Same pattern as ADR 0005's acceptance bar.)
- A first test expected a stored vector to find itself at ef 5. It didn't: measured 41 / 47 / 50 of 50 at
  ef 1 / 5 / 10. Approximate search can miss an exact copy when the beam is narrow. The test now pins that.
- SIFT-small: recall@10 0.909 / 0.957 / 0.997 / 1.0 at ef 10 / 20 / 40 / 80, with 222 / 311 / 461 / 704 distance
  computations per query (brute force: 10,000). Above flat NSW at every ef.
- The Day 8 layer-1 island costs little here: 0.901 vs 0.924 recall at ef 10 for queries in vs outside it,
  0.995 vs 1.000 at ef 40; a graph without the island has the same overall recall. Re-check at 1M (gate B4).
