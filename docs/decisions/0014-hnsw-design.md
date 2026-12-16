# 14. The HNSW design, in one place (Gate B2)

Date: 27 Dec 2026 (done 16 Dec) · Status: accepted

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
rules hold, 0 unreachable on every layer; **recall@10 0.965 at efSearch 16** (262 distance computations per
query), 0.980 at 20 (302), 0.996 at 40. **Gate passes** (≥ 0.95 at some efSearch ≤ 100).

At recall 0.98: about **13,000 QPS vs brute force's 667** (19.5×), with 33× fewer distance computations (302 vs
10,000). The time ratio is below the distance ratio because graph search adds random memory access, heap work and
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

**M, re-timed (efC 200):** fastest efSearch reaching 0.95: M = 8 at ef 40 (0.989, 10,300 QPS), M = 16 at ef 20
(0.980, 13,000), M = 32 at ef 10 (0.950, 16,800). For the same recall 0.98, M = 16 is fastest (13,000 vs 11,800 at
M = 32, which pays for more links per step). Memory 6.45 / 7.04 / 8.25 MiB. M = 16 stays the default.

## Timing note

A process I didn't start (another session's `python`, ~3.5 cores) ran during the sweeps, so these times are not
quiet-machine times. Two back-to-back runs agreed within 0.2–8%; recall and distance counts are exact and
unaffected. A fully quiet re-run is still open.
