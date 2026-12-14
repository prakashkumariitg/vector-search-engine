# 2. Brute-force index as the ground truth; one "smaller is closer" convention

Date: 14 Dec 2026 · Status: accepted

## Context

HNSW is approximate. Its quality is its recall: the share of the true k nearest neighbours it returns. That needs
exact answers to compare with, from code simple enough to trust.

## Decision

- **`BruteForceIndex`** scans every vector. Vectors are stored row-major in one contiguous `std::vector<float>`,
  so a query is one sequential pass over memory.
- **Top-k with a max-heap of size k** (worst kept on top): O(n log k) per query instead of O(n log n) for a full sort.
- **One convention for every metric: smaller distance = closer.** Inner product is reported negated, so the heap,
  the result order and the later recall code never need a per-metric branch.
- **Equal distances are ordered by id.** Results are deterministic, so tests can compare exactly. Recall comparisons
  with HNSW won't depend on which of two equally close vectors happened to come first.
- **Bad input is rejected when it arrives** (wrong length, NaN or infinity, duplicate id), not met later as a
  silently wrong distance. A failed `add` leaves the index unchanged.

## Consequences

- Tested against a full sort on 2,000 random vectors, 50 queries, k = 1/10/100, both metrics, with and without
  exact ties, with vectors added in shuffled id order. Two planted bugs in the tie handling were both caught.
- Brute force is O(n·dim) per query: fine as ground truth on SIFT1M (1M × 128) computed once and saved, too slow
  as a real index. Making it fast is HNSW's job.
