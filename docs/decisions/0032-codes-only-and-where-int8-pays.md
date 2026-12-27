# 32. Codes only, and where int8 actually pays off

Date: B8 session 3 (23 Dec 2026) · Status: accepted

## Context

ADR 0031 measured search on int8 codes on SIFT-1M with one thread: float32 recall with re-ranking 20, but no speed-up
(1.00–1.03×), and memory grew because the float32 vectors stayed. Two questions were left: what does the index cost
without the floats, and is there any setting where 4× fewer bytes per vector is faster?

## Decision

- **`HnswIndex::drop_float_vectors()`**: after `quantize()`, frees the float32 vectors (codes only). The index becomes
  **search-only**, and says so: re-ranking (nonzero `set_rerank`), `add` / `add_with_level` / `add_many`, `save` and
  `quantize` throw `std::logic_error` (adding needs floats to choose links; the v1 file format stores floats). `save`
  refuses before creating its temporary file. Search answers are exactly those of codes-only search before dropping.
  Bench: `--quantize --drop-floats`.
- **The experiment chosen from the cache sizes** (16 MB L3): SIFT-small (floats and codes fit), a new **clustered 100k**
  set (`scripts/make_clustered.py 100000`: floats 49 MiB don't fit, codes 12 MiB do) and SIFT-1M (neither fits); and
  SIFT-1M and 100k again on **16 threads**. `scripts/quantization_ab.py --configs ... --variants float,r0,r20,drop
  --threads N`.

## Measured

`docs/results/quantization-ab-1thread-20261223` and `-16threads-20261223`: 3 interleaved runs per variant, one thread
pinned or 16 unpinned; QPS ratio to float32 (of medians):

| | rows (ef) | codes only | **re-rank 20** | floats dropped |
|---|---|---:|---:|---:|
| SIFT-small, 1 thread | 20 / 80 | 1.04 / 1.06× | 0.95 / 1.00× | 1.04 / 1.05× |
| **clustered 100k, 1 thread** | 20 / 40 / 100 | 1.33 / 1.33 / 1.27× | **1.15 / 1.20 / 1.20×** | 1.34 / 1.33 / 1.28× |
| SIFT-1M, 1 thread | 40 / 80 / 200 | 1.05 / 1.05 / 1.03× | 1.00 / 1.02 / 1.01× | 1.01 / 1.02 / 1.02× |
| clustered 100k, 16 threads | 20 / 40 / 100 | 1.01 / 1.04 / 1.23× | 0.99 / 1.05 / 1.23× | 1.00 / 1.06 / 1.22× |
| **SIFT-1M, 16 threads** | 40 / 80 / 200 | 1.44 / 1.47 / 1.47× | **1.38 / 1.42 / 1.52×** | 1.44 / 1.40 / 1.46× |

Recall@10 (deterministic):

| | float32 | codes only / dropped | re-rank 20 |
|---|---:|---:|---:|
| SIFT-1M ef 40 / 80 / 200 | 0.9265 / 0.9740 / 0.9955 | 0.9214 / 0.9658 / 0.9855 | 0.9269 / 0.9740 / 0.9955 |
| clustered 100k ef 20 / 40 / 100 | 0.982 / 1.000 / 1.000 | 0.950 / 0.964 / 0.964 | 0.984 / 1.000 / 1.000 |

Index memory: SIFT-1M **673 MiB float32, 795 with codes, 307 with the floats dropped** (2.2× smaller); 100k: 67 /
79 / 30 MiB. SIFT-1M 16-thread float32 QPS at ef 80: 23,275 (gate B6: 22,882). QPS ranges within 7% except one
16-thread 100k float run at ef 20 (35,608 against 46,227; 100 queries over 16 threads make ~2 ms passes).

**Predictions (written in the lesson) vs results:**
- Dropping the floats: ~300 MiB, recall and QPS as codes only → **307 MiB; identical answers (tested); QPS
  1.01–1.02× vs 1.03–1.05×**: right.
- 100k, one thread, codes 1.2–1.5× (codes fit in L3, floats don't) → **1.27–1.34×**: right. The cache explanation
  of ADR 0031's "no speed-up" holds: where neither fits (SIFT-1M) or both fit (SIFT-small), codes change little.
- SIFT-1M, 16 threads, 0.95–1.05× (bandwidth not saturated) → **wrong: 1.44–1.47×**. My arithmetic (~16 GB/s against
  ~50 GB/s) used peak sequential bandwidth; the walk makes random 64-byte reads from 16 threads at once, which a
  laptop's memory serves far below peak, and the hardware prefetcher fetches extra lines too. A reading, not
  measured with bandwidth counters.
- New: on the clustered set codes alone lose much more recall (1.000 → 0.964) than on SIFT (0.974 → 0.966): its
  points are tight clusters (spread 0.3), so neighbour gaps are small against the step. Re-ranking 20 recovers all
  of it.

## Consequences

- **Re-rank 20 (2k) is the setting to recommend:** float32 recall everywhere measured, at 1.15–1.20× (data whose
  codes fit in cache), 1.38–1.52× (SIFT-1M, 16 threads) and 1.00–1.02× (SIFT-1M, one thread).
- **Codes only, floats dropped:** 2.2× less memory on SIFT-1M, for 0.8–1 point of recall (SIFT) or 3.6 (clustered).
- **The comparison with hnswlib / FAISS (ADR 0026, 0029) is float32 against float32;** quantized vsearch against their
  float search wouldn't be fair (FAISS has its own `IndexHNSWSQ`). Not claimed.
- Not done: adds and saving with codes only (format v2), a codes-only build. B8 continues with tombstone deletes.

## Gate B8 re-run (27 Dec, fresh clone)

Re-rank 20 ÷ float32: clustered 100k one thread 1.08 / 1.25 / 1.22× (ef 20 / 40 / 100; committed 1.15 / 1.20 / 1.20×);
SIFT-1M one thread 1.02 / 1.03 / 1.03×; SIFT-1M 16 threads 1.33 / 1.41 / 1.43×. Quote 100k as 1.08–1.25×: its runs
vary by up to ±10% (`docs/retrospective-b8.md`).
