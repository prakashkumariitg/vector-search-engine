# 28. Software prefetching in search

Date: B7 session 2 (23 Dec 2026) · Status: accepted

## Context

The profile (ADR 0027) showed search on SIFT-1M waiting on memory: IPC 0.46, 9,709 cache lines per query from RAM,
the distance function 67% of the time with ~3/4 of its samples on the instruction after each vector's first load.
The neighbour list is known before any of its distances, but the loads happened one at a time: each distance plus the
heap work fills the out-of-order window before the next vector's load can start.

## Decision

- **Two passes over an expanded node's neighbours** in `search_layer`: pass 1 checks the visited marks, collects the
  new neighbours in a fixed 64-entry buffer on the stack and calls `prefetch(node)` for each; pass 2 computes their
  distances in the same order. The same nodes are marked and offered in the same order, so **results are
  bit-identical** to the one-pass loop (tested for every line count, metric, dimension, k and ef, and through
  `search_many`).
- `prefetch` is an optional argument; with none (building, NSW, prefetching off) the **original one-pass loop** is
  compiled (`if constexpr`), because the two passes alone cost 4–10%.
- **`HnswIndex::set_prefetch_lines(n)`**: prefetch the first `n` 64-byte lines of each new neighbour's vector
  (`prefetch_read`: `__builtin_prefetch` / `_mm_prefetch`; clamped to the vector's length). **Default 8**, a whole
  128-dimension vector, chosen by measurement. Not saved with the index. Bench: `--prefetch N`.
- Tests: answers identical; each new neighbour prefetched exactly once and before its batch's distances, in batches
  that really hold several nodes; lists longer than one batch; the knob. Six planted bugs, each caught: distances in
  reverse order, prefetching every neighbour, prefetching just before each distance (would pass every check but the
  batch-size one, which was added for it), the buffer not emptied, a node offered twice after a full batch, the
  one-pass loop used even when prefetching.

## Measured

**Lines per vector** (`scripts/prefetch_ab.py`: separate processes pinned to one CPU, interleaved and rotated, 3 runs,
identical recall and distance counts checked; `docs/results/prefetch-ab-20261223`). Speed against prefetching off:

| | SIFT-1M ef 40 | ef 80 | ef 200 | SIFT-small ef 20 | ef 80 |
|---|---:|---:|---:|---:|---:|
| 1 line | 1.20× | 1.16× | 1.16× | 1.11× | 1.04× |
| 2 / 4 lines (first run) | 1.10–1.11× | 1.10–1.16× | 1.08–1.11× | 1.11–1.15× | 1.21–1.23× |
| **8 lines** | **1.40×** | **1.42×** | **1.41×** | 1.11× | 1.10× |
| the old one-pass code | 1.06× | 1.04× | 0.99× | 1.10× | 1.10× |

8 lines against the old code: **SIFT-1M 1.31–1.42× faster** (3,671 vs 2,678 QPS at ef 80), SIFT-small unchanged
(1.00–1.01×). 8 lines' range overlaps no other variant's on SIFT-1M.

**A mistake on the way:** the first version collected the new neighbours in a `std::vector`, growing 1 → 2 → … → 32
for each of the ~4 `search_layer` calls per query: with prefetching off it was **21–31% slower than the old code on
SIFT-small** (run 1). A fixed buffer brought that to 4–10% (run 2), and compiling the old loop when nothing is
prefetched to zero.

**Counters** (`bash bench/profile_search.sh`, `docs/results/profile-sift1m-prefetch8`; before: ADR 0027):

| per query, SIFT-1M ef 80 | before | with prefetching | predicted |
|---|---:|---:|---:|
| cycles | 941,616 | **663,553** (−30%) | |
| IPC | 0.46 | **0.75** | ~0.6 |
| lines waited for from RAM | 9,709 | **3,184** (−67%) | < 4,000 |
| lines brought by software prefetch | 0 | **6,800** | 8,000–10,000 |
| lines brought by the hardware prefetcher | 10,795 | 6,451 | |

Where the time goes now (self time over all samples except loading; see the note below): distance **37%** (was 68%),
visited table 19% (12%), heap 14% (11%), neighbour lists 14% (6%), the prefetch instructions themselves 12%. In
absolute cycles distance time fell ~60%; the visited marks and neighbour lists now wait instead. Inside the distance
function the samples moved from the load's shadow (`sub`, 72%) to the multiplies.

**Against hnswlib and FAISS** (`bench/compare.py --config bench/compare_sift1m.json`, one search thread, 3 runs,
`docs/results/compare-sift1m-1thread-prefetch`, `docs/compare-sift1m-1thread-prefetch.png`). QPS ratio to vsearch at
equal recall:

| recall@10 | hnswlib, before | **hnswlib, now** | FAISS, before | **FAISS, now** |
|---:|---:|---:|---:|---:|
| 0.90 | 1.30× | **1.07×** | 1.43× | **1.07×** |
| 0.95 | 1.33× | **1.05×** | 1.48× | **1.08×** |
| 0.97 | 1.39× | **1.03×** | 1.45× | **1.04×** |
| 0.99 | 1.45× | **1.02×** | 1.51× | **1.04×** |

Latency at ef 80 (recall 0.974): vsearch p50 / p99 **288 / 471 µs** (was 428 / 719), hnswlib 280 / 541, FAISS 306 /
522: our p99 is now the lowest. hnswlib and FAISS were also 6–10% faster than in the first session (between-session
drift, ADR 0017): the claims are the within-run ratios. QPS ranges at most 13% of the median.

**Predictions vs results:** +15–30% → **+31–42%** (more); RAM lines < 4,000 → 3,184; IPC ~0.6 → 0.75; SIFT-small ±5% →
unchanged; **"one line wins or ties" → wrong: all 8 lines win clearly** (with one line the distance still waits for
lines 2–8; the annotated loop had a second hot spot on the second line); gap to hnswlib ~1.1× → **1.02–1.07×**.

**A profiling note:** with prefetching, about a quarter of all samples (distance code) had frame-pointer stacks ending
at `_start`, so the "inside search" filter dropped them (it showed 61% inside search). The sampled instruction is
always right, so `bench/profile_summary.py` now also reports self time over all samples except loading the index;
on the first profile both methods agree (distance 67.3% / 67.6%).

## Consequences

- vsearch is within **2–7% of hnswlib and 0–8% of FAISS** at equal recall on one thread; that is the README's "why we
  are X% below hnswlib".
- The remaining waits are the visited marks (4 MB of `uint32_t` epochs) and the neighbour lists: next candidates are
  prefetching the marks and the next candidate's list, or smaller marks (16-bit epochs: 2 MB).
- Building does not prefetch yet (it uses `search_layer` without a prefetch function); the same change could speed
  up insertion.
- 8 lines is tuned for 128 dimensions; for much larger vectors the right count needs measuring (8 lines is the first
  512 bytes).
