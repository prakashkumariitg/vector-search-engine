# 4. How recall and speed are measured

Date: 16 Dec 2026 (done 14 Dec) · Status: accepted; **speed method extended by ADR 0017** (3 separate runs,
pinned to one CPU, interleaved, 101 timed passes for HNSW rows). The recall definition stands.

## Context

Every claim this project makes about HNSW is a pair: quality and speed. Either one alone is meaningless.
Both need definitions fixed before the first HNSW number exists, so that later numbers can't be bent to look good.

## Decision

**Recall.** recall@k = |first k returned ∩ first k of the ground truth| / k, averaged over queries. Order inside
the top k doesn't count; a repeated id counts once; fewer than k results count the missing ones as misses.
The headline is **recall@10 (10@10)**, never 1@10, which is a far easier target.

**Ground truth.** The dataset's official file, after checking our brute force reproduces it: at every rank of the
top-100 for all 100 SIFT-small queries, our distance equals the official id's distance exactly. 18 ids differ,
all exact ties (SIFT distances are whole numbers below 2^24, so float32 computes them exactly: equal means equal).
Recall is id-based; ties were checked separately and none sits on the top-10 or top-100 boundary, so brute force
scores 1.0 at @1, @10 and @100.

**Speed.** `vsearch_bench`: Release build, one thread, `steady_clock`, one warm-up pass, then N timed passes over
all queries; report the median pass (min and max too), as QPS and µs/query. Only searches are timed. Hardware is
stated with every number.

## Consequences

- First number: brute force on SIFT-small = **1,232 µs/query (811 QPS)**, single thread, Ryzen 7 7435HS.
- That was ~3× slower than expected. Measured cause (scratch experiment, same shape of data): the distance loop
  has one float accumulator, so each add waits for the previous one, and the compiler may not reorder float adds
  (it would change rounding). Four accumulators: 1,124 → 327 µs/query. Not changed yet: SIMD distances are gate B5.
- p50/p99 per query come later, when concurrency makes the tail matter.
