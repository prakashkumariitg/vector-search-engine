# 15. Flat link layout: a fixed slot per list

Date: 28 Dec 2026 (done 16 Dec) · Status: accepted; **speed gain corrected at Gate B-MVP** to ≈ +7–8% (see the end).

## Context

Links were `std::vector<std::vector<std::vector<NodeId>>>` (node → layer → links): reading a list meant three
dependent reads in three places, and SIFT-small's graph used 20,643 heap blocks. The other half of the Day 15 plan,
the generation-counter visited list, was done on Day 10 (ADR 0010).

## Decision

- **Flat arrays with a fixed slot per list**, as hnswlib: a slot is [count, cap + 1 link places] (one place for
  the link held briefly before a trim). Layer 0: one array, node n's slot at n × (2M + 2): one address
  calculation, no pointer chase. Upper layers (~1/M of nodes): a second array, consecutive slots per node, found
  through a 4-byte offset per node.
- **API:** `links()` returns a `std::span` (a view); writes go through `add_link` / `set_links`, which throw
  instead of writing past a slot into the next node's.
- **Danger, documented:** a view dangles if `add_node` grows the arrays. Insert adds the node before linking, so it
  never holds one across; a test grows the graph 5,000 nodes without `reserve`, and ASan in CI catches a
  use-after-free if code ever does.
- **Vectors stay in their own array** (hnswlib packs them into the same block): search reads a node's links once,
  then its *neighbours'* vectors, which are elsewhere either way.

## Measured

Same graph, same work: recall and distance counts **identical** before and after at every efSearch on both
datasets, so every time difference is layout. Old and new benchmark binaries run alternately on a quiet machine
(CPU ≤ 19%), M = 16, efC = 200.

- **200,000 × 128 clustered vectors** (100 MB, 6× the 16 MB L3; `scripts/make_clustered.py`, exact truth): faster
  in 8 of 8 pairs, **+1.5% to +37%, median ≈ +20%** (efSearch 10–100; **corrected on Day 18 to ≈ +7–8%**, see
  below); builds 11–13% faster (158–162 s →
  138–145 s).
- **SIFT-small** (5 MB, fits in L3): median ≈ +2%, within noise (−6% to +14%). In L3 a pointer chase costs ~12 ns,
  not ~90 ns, so there's little to save.
- **Memory:** 738 → 704 B/node (list headers 50 B → 8 B of bookkeeping; link slots 136 → 143 B, the count now
  stored in the slot); heap blocks **20,643 → 4** (200k: 413,116 → 4).

## What went wrong first (kept, because it's the lesson)

Two earlier runs overlapped other processes on the machine. They gave "+15–28% on SIFT-small" and then "no more
on the big set than on SIFT-small", both wrong. Load spikes slowed whichever binary happened to run during them.
Rule since: sample load before every run, alternate binaries, and re-run anything measured under load before
concluding.

## Re-measured at Gate B-MVP (Day 18): the gain is real but smaller

The Day 15 runs had two flaws found later: the thread was not pinned (Day 17: unpinned runs vary ~20% on this
laptop) and each timed pass on the 200k set lasted only ~10 ms (100 queries at ~10,000 QPS). Re-measured with the
same two commits (`a209e6e` before, `2f790ff` after), every run pinned to one CPU, alternating:

- **5 passes of ~10 ms (as on Day 15), pinned:** the layout looked *slower* (−17% to 0%). Noise: the sign itself
  wasn't reliable.
- **101 passes (~1 s per row), pinned:** faster in **9 of 9** row-pairs: ef 10 +14 / +1 / +8%, ef 40 +6 / +2 / +9%,
  ef 100 +5 / +8 / +14%. **Median ≈ +7–8%** (not ≈ +20%). Builds 5–21% faster (median ≈ 10%). Recall and distance
  counts identical throughout.

The corrected figure replaces ≈ +20% wherever it was quoted. The decision stands (4 heap blocks instead of 20,643,
704 instead of 738 B/node, and a measured if modest speed gain beyond cache); the lesson about short timed
intervals went into `scripts/run_results.py` (101 passes for HNSW rows) and ADR 0017.

## Consequences

- Five planted layout bugs caught (slot one short, missing full check, upper-layer index off by one layer, count
  not updated, wrong upper offset). The missing full check is caught only by the direct slot test: normal
  insertion never overfills a slot.
- Next for speed: the remaining misses are the neighbours' vectors (8 cache lines each, ~90% of bytes touched);
  software prefetch of the next vectors (as hnswlib does) and SIMD distances (gate B5) target those.
