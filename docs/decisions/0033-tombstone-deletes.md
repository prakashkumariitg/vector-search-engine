# 33. Tombstone deletes

Date: B8 session 4 (23 Dec 2026) · Status: accepted

## Context

Gate B8 asks for tombstone deletes: deleted vectors never returned, recall after 10% deletes measured. Removing a
node from a proximity graph cuts the routes that pass through it (a node linked only from it becomes unreachable);
repairing the neighbours' links is expensive and changes graph quality. FAISS's HNSW has no removal; hnswlib marks.

## Decision

- **`HnswIndex::remove(id)`** marks the node deleted (one byte per node) and frees the id (adding it again makes a new
  node; the old one stays a tombstone). Returns false for an id not in the index. `size()` counts live vectors,
  `node_count()` graph nodes, `deleted_count()` tombstones. Memory isn't reclaimed (rebuild to compact). Python:
  `Index.remove(ids)` returns how many were present.
- **Search walks through deleted nodes but never returns them:** `search_layer` takes an `accept` filter; a rejected
  node still enters the candidate heap (it is a road) but not the results, and the search stops early **only once
  the results hold ef live nodes** (else k live results could be cut short behind tombstones; hnswlib does the
  same). With no deletes the default `AcceptAll` compiles to exactly the old loop, and the index uses the filter only
  while something is deleted. Upper layers (greedy descent) and insertion are unfiltered: navigation only.
- **Check rule 8** now allows tombstones: live nodes map back from their id; a deleted node's id is free or belongs
  to a newer live node; the marks and the count agree.
- **Save refuses while anything is deleted** (`std::logic_error`, before any file is created): format v1 has no
  deletion marks, and saving silently would bring deleted vectors back after a load. Format v2 later.

Tests: `tests/test_delete.cpp` (7): never returned (search, search_many, quantized with and without re-ranking),
k live results with the 60 nearest nodes deleted, recall against the live truth, everything deleted, remove /
re-add, save refuses; one Python test. Seven planted bugs, all caught (the old stopping rule crashes: with
deletes the results heap can be empty when it's read).

## Measured

`bench/delete_study.py` on the saved SIFT-1M index, one thread pinned, median of 3 passes; recall against the exact
top 10 **recomputed over the vectors left** (`docs/results/delete-study-0.1`, `-0.3`):

| | 10% deleted | 30% deleted |
|---|---:|---:|
| deleted ids returned (10,000 queries × 7 ef) | **0** | **0** |
| recall@10 at ef 40 / 80 / 200, before → after | 0.9265 → 0.9330, 0.9740 → 0.9775, 0.9955 → 0.9959 | → 0.9470, 0.9838, 0.9971 |
| recall against the old truth at ef 200 | 0.8953 | 0.6976 |
| QPS after ÷ before at the same ef | 0.81–0.87× | 0.68–0.73× |
| **QPS after ÷ before at equal recall 0.93 / 0.95 / 0.97 / 0.99** | **0.87 / 0.89 / 0.89 / 0.94×** | **0.84 / 0.88 / 0.87 / 0.89×** |
| time to delete | 0.044 s | 0.107 s |

**Predictions (written in the lesson) vs results:**
- Zero deleted ids returned → **0**: right.
- Recall changes ≤ 0.005 at ef 80 → **+0.0035, but upward**, which I didn't expect: the search keeps going until it
  has ef *live* results, so at one ef it does more work and finds more.
- QPS −3–8% → **−13 to −19% at the same ef; −6 to −13% at equal recall**. Comparing at the same ef mixes the cost
  with the extra search; at equal recall, what's left is the real cost: tombstones still cost distance computations
  that can never become results.
- Against the old truth recall is capped near 1 − share (0.90, 0.70), as the lesson's exercise said: the truth has
  to be recomputed.

## Consequences

- Deletes are cheap (0.04 s for 100,000) and safe (never returned, tested); search pays 6–13% at 10% deleted and
  11–16% at 30% at equal recall. Rebuild when tombstones grow large; not automated.
- Not done: saving with deletions (format v2), compaction, repairing links. B8's feature work is complete; next is
  the gate run.
