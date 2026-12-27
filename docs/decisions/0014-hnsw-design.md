# 14. The HNSW design, in one place (Gate B2)

Date: 27 Dec 2026 (done 16 Dec) · Status: accepted

**Later changes** (the decision below is kept as it was made): [ADR 0015](0015-flat-link-layout.md) flat link layout;
[ADR 0024](0024-concurrent-search.md) concurrent search; [ADR 0025](0025-parallel-build.md) parallel build;
[ADR 0028](0028-prefetching.md) prefetching; [ADR 0031](0031-quantized-graph-search.md) int8 search;
[ADR 0033](0033-tombstone-deletes.md) deletes.

This summarises the HNSW design that ADRs 0005–0013 built up piece by piece, with the Gate B2 measurements.

## The design

- **Layers.** Each node draws a level with P(level ≥ l) = M⁻ˡ (ADR 0007), so each layer holds about 1/M of the one
  below and there are about log_M(n) layers. Upper layers are sparse, with long links, and only route; layer 0
  holds every node.
- **Degrees.** At most **M** links per node on upper layers and **2M = M0** on layer 0, where the final, precise
  search happens. Lists over the cap are trimmed (ADR 0008).
- **Search (Algorithm 5, ADR 0009).** Greedy descent with a beam of 1 from the entry point down to layer 1, then
  a beam search (Algorithm 2, ADR 0005) of width max(efSearch, k) on layer 0.
- **Insert (Algorithm 1, ADR 0008).** Read the entry point before adding the node; greedy descent above the node's
  level; on each layer from there down, a beam search of width efConstruction, then neighbour selection; links
  both ways; trim overflowing lists with the same selection.
- **Neighbour selection (Algorithm 4, ADR 0011).** The heuristic, by default: keep a candidate only if no kept
  neighbour is strictly closer to it than the node is (ties keep). Keeps links in different directions, including
  the ones that bridge clusters. Simple "M closest" is kept as an option for comparison.
- **Supporting choices.** Epoch-marked visited table, one per thread for search (ADR 0010); memory counted by
  capacity (ADR 0010); invariant checker after every build in tests and in the bench (ADR 0012); L2, inner
  product, cosine by normalising (ADR 0013).
- **Defaults:** M = 16, efConstruction = 200, efSearch chosen per query by the caller.

## Gate B2 (fresh clone of 08f8df8, Release, 16 Dec)

0 warnings; 106 of 106 tests, none skipped; SIFT-small checksum verified. M = 16, efC = 200: build 4.0 s, all 8
rules hold, 0 unreachable on every layer (build 3.4 s on the quiet re-run); **recall@10 0.965 at efSearch 16** (262 distance computations per
query), 0.980 at 20 (302), 0.996 at 40. **Gate passes** (≥ 0.95 at some efSearch ≤ 100).

At recall 0.98 (quiet machine, two runs): **15,400–16,600 QPS vs brute force's 807–811** (about 19–20×), with
33× fewer distance computations (302 vs 10,000). At efSearch 16: 18,700 QPS in both runs. The time ratio is below the distance ratio because graph search adds random memory access, heap work and
visited-table checks per distance; the flat layout (Day 15) targets that.

## Two open questions answered

**Does efConstruction still saturate with the heuristic?** Later than with simple selection. Recall@10 at
efSearch 20, efC 25 / 50 / 100 / 200 / 400:

| Selection | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| heuristic | 0.931 | 0.959 | 0.976 | 0.980 | 0.981 |
| simple | 0.954 | 0.953 | 0.957 | 0.957 | 0.957 |

Simple selection is flat from efC 25: with more candidates it still keeps the same closest few, and layer 1 stays
split (294 unreachable at every efC). The heuristic improves until about 200: with more candidates it finds
better-spread links. At efC 25 the heuristic is *worse* (0.931): from a small candidate set it keeps few links
(sparser graph, fewer distances per query). So efC 200 is the right default for the heuristic; 400 costs 1.7×
the build time for +0.001.

**M, re-timed on a quiet machine (efC 200, two runs each):** at recall ≈ 0.98, M = 8 needs ef 40 (0.989,
12,700–12,900 QPS), M = 16 ef 20 (0.980, 15,400–16,600), M = 32 ef 20 (0.984, 14,100–14,900). M = 16 is fastest
for that recall; M = 32 pays for more links per step. Builds 2.9 / 3.4 / 3.6 s. Memory 6.45 / 7.04 / 8.25 MiB. M = 16 stays the default.

## Timing note

The first sweeps ran while another session's process used ~3.5 cores (brute force measured 667 QPS, HNSW 13,000
at 0.98). All times above are from a re-run after it finished (CPU 7–9% before and during): brute force back to
807–811 QPS, matching Day 3. The load slowed both by ~18%, so ratios and every conclusion were unchanged. Run to
run spread: under 1% at efSearch ≤ 16, up to 8% at 20–40, up to 20% at 64 (single short passes; quote ranges).
Recall and distance counts are exact.
