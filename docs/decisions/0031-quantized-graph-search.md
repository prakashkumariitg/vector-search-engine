# 31. HNSW search on int8 codes, with re-ranking

Date: B8 session 2 (23 Dec 2026) · Status: accepted

## Context

ADR 0030 chose int8 scalar quantization and measured the quantizer alone: by brute force, codes lose ~1% recall@10
on SIFT-1M and re-ranking 2k candidates with float32 recovers it. This session puts the codes in the graph search.

## Decision

- **The graph is built with float32** (links chosen with exact distances); `HnswIndex::quantize()` then trains the
  quantizer on the stored vectors and keeps one byte per value. Vectors added later are encoded with it (clamped
  values counted). Not saved with the index: re-run after `load()` (format v2 can come later).
- **Search walks the graph on codes:** the same `search_layer`, with the code distance and the codes (2 lines for
  128 dimensions) prefetched. Then **`set_rerank(R)`** re-measures the best R of the beam (at least k) with float32
  and re-sorts; R = 0 keeps the code distances (halved for cosine: unit vectors give |a - b|² = 2 - 2 cos).
  L2 and cosine only.
- **The code kernel** follows ADR 0023: AVX2 widens 8 bytes to 8 floats, decodes as `lo + c * step` (multiply, then
  add) and accumulates like `l2_squared`; the scalar kernel does the same operations in the same 32-lane order, so
  the code distance is **bit-identical to `l2_squared(query, decode(code))`** in both kernels (tested for dims
  1–128).
- **The float32 vectors stay in memory** for re-ranking: the index grows by the codes (SIFT-1M 673 → 795 MiB); what
  shrinks is what the walk touches (128 B per vector instead of 512).

Tests: `tests/test_quantized_search.cpp` (8): bit-identical kernels; on data that quantizes losslessly, quantized
search equals float search exactly (ids and distances); re-ranked results carry exact distances, codes-only results
code distances (cosine halved); re-rank below k still returns k; recall within 0.01 (re-ranked) and 0.05 (codes only)
of float search; later adds encoded and clamping counted; `search_many` agrees; memory counted; not saved. Six
planted bugs, all caught. 171 C++ tests in both kernels.

## Measured

`scripts/quantization_ab.py` (3 interleaved runs, pinned, one thread; `docs/results/quantization-ab-20261223`):

| | float32 | codes only (R 0) | re-rank 20 | re-rank whole beam |
|---|---:|---:|---:|---:|
| SIFT-1M recall@10, ef 40 / 80 / 200 | 0.9265 / 0.9740 / 0.9955 | 0.9214 / 0.9658 / 0.9855 | **0.9269 / 0.9740 / 0.9955** | the same as R 20 |
| SIFT-1M QPS ÷ float32 | 1 | 1.02 / 1.03 / 1.00× | 0.98 / 0.97 / 0.97× | 0.93 / 0.89 / 0.91× |
| SIFT-small recall, ef 20 / 80 | 0.980 / 0.998 | 0.973 / 0.988 | 0.980 / 0.998 | 0.980 / 0.998 |
| SIFT-small QPS ÷ float32 | 1 | 1.06 / 1.06× | 0.97 / 1.04× | 0.97 / 0.93× |
| index memory, SIFT-1M | 673 MiB | 795 MiB (122 MiB of codes) | 795 MiB | 795 MiB |

QPS ranges within 6% (SIFT-1M); load 6–13%.

**Predictions (written in the lesson) vs results:**
- Codes only lose ~1 point at ef 80, less at ef 40 → **0.8 and 0.5 points**: right.
- Re-ranking the whole beam within 0.002 of float32 → **equal**, and R = 20 is already enough: right.
- Codes vs float QPS 1.0–1.2× → **1.00–1.03×**: the bottom edge. The memory win was mostly taken by prefetching
  (ADR 0028: RAM waits per query 9,709 → 3,184), and the code kernel executes about twice the instructions per 8
  dimensions (widen, convert, decode), where vsearch is already instruction-heavy (ADR 0029). A reading, not
  measured with counters yet.
- Re-ranking costs under 5% → **R 20: 2–3%, yes; the whole beam: 7–11%, no**: up to 200 float vectors per query
  read without prefetching.

**Caught by CI, not locally:** GitHub's GCC targets FMA by default and fused `lo + c * step` in `decode()` into one
rounding, so the bit-identical test failed there (dim 1: 0.49884364 against 0.498843551). The kernel files were
already compiled with `-ffp-contract=off` (ADR 0023); `scalar_quantizer.cpp` wasn't. Reproduced locally with
`-march=x86-64-v3` (fails before, passes after) and fixed in `027b587`.

## Consequences

- **Recommended setting: re-rank 2k** (20 for k = 10): float32 recall for 2–3% of QPS. Default stays 0 (explicit).
- **On one thread with prefetching, int8 codes are not a speed feature on this machine; they are a memory feature**,
  and only if the float32 vectors leave RAM. Next: a codes-only mode that drops them (128 MiB instead of 512 MiB of
  vectors, recall 0.9658 at ef 80), and the 16-thread comparison, where memory bandwidth is shared and fewer bytes
  may matter more.
