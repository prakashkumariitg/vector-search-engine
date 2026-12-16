# 7. Random levels (mL = 1/ln M) and the layered link structure

Date: 19 Dec 2026 (done 14 Dec) · Status: accepted; **the link storage layout (node → layer → links) is superseded
by ADR 0015** (flat slots). Levels, caps and the entry-point rule stand.

## Context

Flat NSW starts every search at one fixed node far from the query. HNSW adds sparse upper layers, like a skip
list's express lanes: each node gets a random top level, upper layers route a search to the right region in a
few long hops, and layer 0 finishes with the full beam search.

## Decision

- **Level = floor(−ln(U) · mL), mL = 1/ln M, U in (0, 1].** Then P(level ≥ l) = M^−l: each layer holds ~1/M of
  the one below, the number of layers is ~log_M n, and upper layers add only 1/(M−1) extra link lists per node.
- **U is built from the engine's raw bits** (top 53 bits of `std::mt19937_64`, then 1 − x), not with
  `std::uniform_real_distribution`. The engine's sequence is fixed by the C++ standard; a distribution's mapping
  is not, and levels decide the graph, so the same seed must give the same graph on every compiler.
  A test with recorded levels for seed 42 runs in CI on GCC, Clang and MSVC.
- `unit_from_bits` is a separate function so its extremes are tested directly: U = 0 (ln 0 = −∞) happens once in
  2^53 draws and can't be found by sampling. The tallest possible level for M = 16 is 13.
- **`LayeredGraph`:** per node, one link list per layer 0..level; degree caps M on upper layers and 2M on layer 0;
  layer sizes; entry point = first node, replaced only by a strictly taller node. Layout is node → layer → links
  for now (tuned on Day 15). Out-of-range layer access throws.

## Consequences

- Measured layer sizes, M = 16: 10,000 draws → 642 / 34 / 4 above layer 0 (expected 625 / 39 / 2.4);
  1,000,000 draws → 62,350 / 3,877 / 243 / 13 (expected 62,500 / 3,906 / 244 / 15).
- Statistical tests use a 5-standard-deviation tolerance: they essentially never fail by chance, yet catch a wrong
  formula. Planted bugs (mL = 1/ln 2, rounding instead of floor, U allowed to be 0) are each caught.
- The recorded seed-42 levels assume `std::log` gives the same result on every C library. A 1-ulp difference
  could flip a level only if −ln(U)·mL lands within 1e-16 of an integer; CI on three toolchains is the check.
