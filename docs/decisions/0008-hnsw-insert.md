# 8. HNSW insertion (Algorithm 1) with simple neighbour selection, for now

Date: 21 Dec 2026 (done 14 Dec) · Status: accepted

**Later changes** (the decision below is kept as it was made): [ADR 0011](0011-heuristic-neighbour-selection.md)
replaced simple selection with the paper's heuristic; [ADR 0015](0015-flat-link-layout.md) stores links in flat
arrays; [ADR 0025](0025-parallel-build.md) added parallel insertion (`add_many`).

## Context

The pieces exist: `search_layer` (Day 4), link-and-trim (Day 5), random levels and `LayeredGraph` (Day 6).
Insertion ties them together across layers.

## Decision

- **`HnswIndex::add`** = paper Algorithm 1. Read the entry point and top layer **before** adding the node (adding
  a taller node makes it the entry point, and it must not search from itself). Phase 1: greedy (ef = 1) down
  through layers above the node's level. Phase 2: on each layer from min(top, level) to 0, `search_layer` with
  efConstruction, link both ways to the **m closest**, trim over-full lists to that layer's cap (m upper, 2m at
  layer 0), and use **all** results as entry points for the layer below.
- `search_layer` gets each layer's links through a lambda that captures the layer (the restart note's open
  question): one line, and `search_layer` stays unchanged.
- Parameters are validated and defaulted in one function that runs first in the initializer list, so every
  member is built from valid values. `add_with_level` lets tests fix levels by hand.
- Selection stays `select_closest` (Algorithm 3). The heuristic (Algorithm 4) is Day 11, measured against this.

## Consequences

- The lesson's 1-D example (6 nodes, 3 layers, trims on both layers) is reproduced exactly. Four planted bugs are
  each caught, including the entry point read after adding the node.
- **Link quality is limited by the method, not the search:** the share of each node's 8 closest layer-0 links that
  are true 8-NN is 0.762 with efConstruction 100 and 0.765 with an exhaustive insertion search. "Nearest
  neighbour" isn't symmetric (only 42% of 8-NN pairs are mutual on the test data), and a later node links to an
  earlier one only if it's among its own m closest. The test checks normal vs exhaustive (within 0.02), not a
  guessed threshold.
- **Simple selection splits SIFT-small's layer 1:** with m = 16 (upper cap 16), layer 1 (606 nodes) falls into two
  pieces of 317 and 289 with no link between them; 294 nodes unreachable from the entry point. With cap 32 it's
  one piece but cross-links run only one way (288 unreachable); cap 24 happened to leave 2. This is the paper's
  Fig. 2 problem: keeping only the closest neighbours trims away every link between clusters. Layer 0 stays fully
  reachable (0 of 10,000), so every vector can still be found. Effect on recall: Day 9. Fix: Day 11 heuristic.
- SIFT-small build: 4.7 s (3 runs: 4.78 / 4.68 / 4.66), flat NSW 5.2 s. Layer sizes 10,000 / 606 / 35 / 1.
