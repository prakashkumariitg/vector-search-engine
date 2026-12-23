# 30. Round 2: int8 scalar quantization with re-ranking

Date: B8 session 1 (23 Dec 2026; PLAN.md "choose round 2" is 10 May) · Status: accepted

## Context

PLAN.md offers two round-2 features for gate B8: **int8 scalar quantization + re-rank** (the default) or **filtered
search** at 1 / 10 / 50% selectivity. The B8 gate wants the chosen one done with its trade-off measured, plus
tombstone deletes.

## Decision

**Scalar quantization**, because:
- B7 showed search is limited by memory (ADR 0027–0029); 1 byte per value instead of 4 cuts the vector bytes 4×.
- Its trade-off is one clean curve (memory per vector against recall), measurable with the existing harness.
- "How do you fit a billion vectors?" is the standard vector-database interview question.
- Filtered search is mostly an API question, and its hard part (very selective filters disconnect the graph) needs
  design work out of proportion to one gate.

**The quantizer** (`include/vsearch/scalar_quantizer.hpp`): per dimension, the range [lo, hi] of the training
vectors split into 255 equal steps; `code = round((x - lo) / step)`, decoded as `lo + code * step`. Error at most
step / 2 inside the range; values further out are clamped to 0 / 255 and **counted** (a sign to retrain). A
constant dimension gets step 0 (decodes exactly; no 0 / 0). Distance is **asymmetric**: the query stays float32,
only the stored side is approximate.

**Session 1 measures the quantizer alone, by brute force**, before any graph: if the codes themselves lose recall,
no graph search can win it back. Sessions after: search the HNSW graph on codes and re-rank the best R with float32;
the AVX2 code distance; the memory / recall / QPS table; then tombstone deletes.

## Measured (brute force)

`bench/quantization_study.py`, `docs/results/quantization-study-20261223`: recall@10 against the exact top 10, ranking
every base vector by the code distance, then re-ranking the best R with float32 (R = 10 is codes only):

| dataset | queries | codes only | R = 20 | R = 40 | R = 100 | float32, exact |
|---|---:|---:|---:|---:|---:|---:|
| SIFT-small (10k) | 100 | 0.9900 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SIFT-1M | 10,000 | **0.9890** | **0.9994** | 0.9994 | 0.9994 | 0.9992 |
| synthetic floats (100k, clustered Gaussian, seeded) | 1,000 | **0.9699** | **1.0000** | 1.0000 | 1.0000 | 1.0000 |

No value was clamped (training on the base set); the largest error is exactly half a step, as designed. The exact
column is below 1 on SIFT-1M because the published ground truth breaks distance ties differently; re-ranking matches
it as well as exact search does.

**Memory per 128-dimension vector:** float32 512 B; codes 128 B (4× less); codes plus float32 kept for re-ranking
640 B. For SIFT-1M with the graph (~130 MB): ~650 MB of floats + graph, ~260 MB of codes + graph.

**Predictions (written in the lesson) vs results:**
- SIFT codes only ≥ 0.99 → **0.989–0.990**: at the line. The lesson said SIFT was "nearly lossless" because its values
  are whole numbers and the rounding error is tiny next to the distances; **that reasoning was wrong**: what matters
  is the gap between the 10th and 11th neighbours, often smaller than the error, and whole-number data has many
  near-ties. The step is 0.85, not 1, so whole numbers don't round-trip.
- Synthetic floats 0.90–0.97 → **0.970**, the top of the range.
- Re-ranking 20–40 brings both to ≥ 0.995 → **yes; R = 20 is already enough** (2× k).

## Consequences

- Re-ranking with R = 2k recovers the brute-force recall, so the graph version will default to re-ranking; what it
  costs (QPS, and where the floats live: RAM, disk, or nowhere) is the next measurement.
- A planted bug (no step-0 special case) passes every value test on this machine: 0 / 0 is NaN, and converting NaN to
  a byte is undefined behaviour that happens to give 0. GCC's `-fsanitize=float-cast-overflow` reports it; CI's
  clang UBSan job (`-fsanitize=undefined`, which includes that check in clang) covers it.
- The quantizer isn't saved in the index format yet; that comes with the graph integration (format v2).
