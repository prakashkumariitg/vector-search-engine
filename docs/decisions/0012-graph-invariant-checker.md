# 12. A graph invariant checker that returns a report

Date: 25 Dec 2026 (done 16 Dec) · Status: accepted

**Later changes** (the decision below is kept as it was made): rule 8 got its test on Day 16
(`SaveLoadRejects.DuplicateIdFailsRule8`); [ADR 0033](0033-tombstone-deletes.md) rewrote rule 8 to allow tombstones.

## Context

Each HNSW test file carried its own hand-rolled structure check. Two upcoming changes can break the graph's rules
in ways searches won't show directly: the flat memory layout (rewrites the code that keeps links within caps) and
loading from disk (Day 16: a corrupt file can produce any graph).

## Decision

- **`check_graph(const LayeredGraph&)`** checks seven rules: (1) every list within its layer's cap, (2) no
  self-links, (3) no duplicate links, (4) links point to existing nodes, (5) a link on layer l points to a node
  with level ≥ l, (6) the entry point exists and is on the top layer (and max level matches the tallest node),
  (7) layer sizes match a recount. **`HnswIndex::check()`** adds (8): one id per node, the id map agrees, vector
  storage holds size × dim floats.
- **Reported, not required:** nodes unreachable from the entry point on each layer (one walk per layer that
  ignores corrupt links, so it can't read out of bounds; skipped when the entry point itself is bad). Nothing
  guarantees 0: trims orphan nodes, simple selection made islands, inner product leaves some (below).
- **A report, not an exception:** all violations (stored up to 20, all counted), each naming node, layer and
  rule, so one corruption's several symptoms are visible together. Cost O(total links) + one walk per layer:
  run in tests and after loads, not on every insert.
- **Every HNSW test calls it** after building, replacing the hand-rolled checks.
- Two test hooks on `LayeredGraph` (`set_entry_point_for_testing`, `set_layer_size_for_testing`) create the states
  only a corrupt file could, so rules 6 and 7 are tested now.

## Consequences

- Each hand corruption from the lesson (duplicate, self-link, link to a node not on the layer, link to a missing
  node, over cap) produces exactly one, precise violation. Planted bugs removing each rule are caught: rules 1–5
  at once; rules 6 and 7 survived until the hooks existed. **Rule 8 is not yet tested** (needs the index's
  private tables): the Day 16 corrupt-file tests will cover it.
- **It found a hidden assumption.** "ef ≥ n equals brute force" passed for inner product although 2 of 400 nodes
  were unreachable: those two were never in a top 10. The test now compares against brute force over the
  reachable nodes, and asserts full reachability for L2.
- **Inner product still orphans nodes with the heuristic:** 1,500 random vectors, unreachable layer-0 nodes:
  L2 heuristic 0, simple 15; inner product heuristic 58, simple 115. Investigated on Day 13 (inner product and
  cosine). SIFT-small (L2, default parameters): every rule holds, 0 unreachable on every layer.
