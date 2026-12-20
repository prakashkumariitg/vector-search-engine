# 22. SIFT-1M: getting the data, checking it, and the first build

Date: February session 1, toward gate B5 (done 20 Dec 2026) · Status: accepted

## Context

Gate B5 asks that SIFT-1M load and build, and that its recall, QPS, build time and memory per vector be
recorded, before and alongside AVX2 distances. At 1M × 128 the vectors (512 MB) are 32 times the 16 MB L3 cache,
so this is the first dataset where memory, not arithmetic, may set the speed. The scalar numbers at 1M are the
baseline that AVX2 must be measured against.

## Decision

1. **`scripts/download_sift1m.sh`** fetches TEXMEX's `sift.tar.gz` (168 MB; 577 MB unpacked into `data/sift/`,
   which is git-ignored). TEXMEX publishes no checksums, so the SHA-256 was recorded on the first download and is
   checked before unpacking (trust on first use: it catches a changed or corrupt file later, not a bad first
   download). A wrong hash stops the script before anything is unpacked (planted).
2. **The data is checked a second way, by `tests/test_sift1m.cpp`** (skipped without the data, as in CI): file
   sizes, shapes, values whole numbers 0–255, ground-truth ids in range; then brute force against the official
   ground truth on a sample of queries spread over the 10,000 (default 100, about 12 s in Release;
   `VSEARCH_SIFT1M_QUERIES` changes it). All 10,000 would take about 20 minutes. A misread or corrupt file breaks
   nearly every query; a fault in 1% of queries escapes a 1,000-query sample with probability 0.99¹⁰⁰⁰ ≈ 4 × 10⁻⁵.
   Run once with 1,000 queries (118 s): all 100,000 ranks equal, 1,997 differing ids, every one an exact tie.
3. **The referee checks ties instead of assuming them.** At every rank our distance must equal the official id's
   distance, and now also *our* id's own distance. A planted bug that cut ids to 16 bits kept every distance right
   and wrapped every id above 65,535; it passed the whole suite until this check was added (to the SIFT-small test
   too, where 10,000 ids can't show it).
4. **Memory is reported twice:** the index's own bytes (`HnswIndex::memory()`) and the process peak from the OS
   (peak working set on Windows, `ru_maxrss` on Linux), now printed by `vsearch_bench`.
5. **`save` reserves the exact file size** before serialising, and checks the bytes written against that size (a
   `logic_error` if the format and the formula ever drift apart). Growing the buffer by doubling briefly held the
   old and the new copy.

## Measured (20 Dec 2026, Windows, GCC 14.2 -O3, scalar, one thread, not pinned, quiet machine at 5% load)

One build, so build time is one sample; search rows are medians of 3 passes over all 10,000 queries.

- **Build: 1,147 s (19.1 min)** for M 16, efConstruction 200, seed 42; predicted 13–20 min from 200k's 138 s.
  Layers 1,000,000 / 62,256 / 3,862 / 236 / 20. All 8 rules hold; 0 nodes unreachable on layer 0, 3 on layer 1.
- **Index memory: 673 MiB = 706 B per vector** (vectors 512, links 145 at 22.0 links per node, ids 40,
  bookkeeping 8). Saved file 588 MiB, saved in 2.2 s; **loaded in 2.5 s** (460× faster than building) with
  identical recall and distance counts at every efSearch.
- **Search** (recall@10 / QPS / distances per query): ef 10: 0.707 / 7,847 / 372; ef 20: 0.838 / 5,217 / 544;
  ef 40: 0.927 / 3,255 / 862; **ef 80: 0.974 / 1,867 / 1,457**; ef 120: 0.988 / 1,332 / 2,014; ef 200: 0.996 / 862
  / 3,046. SIFT-small reached 0.980 at ef 20; SIFT-1M needs ef ≈ 80–120 for the same recall, with ~5–7× the
  distances.
- **A distance costs more at 1M:** 352 ns per distance computed at ef 20 (192 µs / 544), against 202 ns on
  SIFT-small (61 µs / 302): about 1.75× more, the cost of cache misses (each vector is 8 cache lines from DRAM).
  Prediction for B5: AVX2 will speed up SIFT-small more than SIFT-1M, because at 1M a larger share of each
  distance is waiting for memory.
- **Process peak: 2,207 MiB building and saving; 1,775 MiB loading.** Loading is fully explained: dataset 512 +
  file buffer 588 + index 673 = 1,773. The build was ~430 MiB above that: the save buffer growing by doubling.
  Loading and re-saving the index, old save against new: peak 1,707 → 1,279 MiB (−428), resaved files
  byte-identical to the original.

## Consequences

- Later sessions load the saved index (2.5 s) instead of building (19 min); the invariant checker runs inside
  every load.
- Build at 1M is the slow step for every experiment that changes construction; B6's parallel build addresses it.
- 3 layer-1 nodes are unreachable from the entry point on that layer. They are still reached on layer 0, where
  every search ends, so answers are unaffected; noted, not fixed.
- Planted: ids cut to 16 bits (survived, then caught by the new tie check), loader stopping at 524,288 rows
  (caught by both SIFT-1M tests), the size formula missing the vectors (16 save / load tests), the buffer not
  reserved (survives: memory only, shown by the measurement above), a wrong archive hash (script exits 1).
- Not done in this session (both done since): AVX2 distances with a scalar fallback and a CPU check (ADR 0023),
  and SIFT-1M numbers under the full method (the update below).

## Update (20 Dec 2026, February session 3): the full method, with the AVX2 kernel

Three separate runs, pinned, interleaved, each building its own index (`run_results.py --only
sift1m_brute,sift1m_hnsw`; `docs/results/sift1m-20261220`). Build **576 s** (575.6–578.0; predicted 10–12 min, 2.0×
faster than the first build's 1,147 s with the old loop); 706 B per vector; process peak 1,253 MiB building without
a save. Recall@10 0.974 at ef 80, **3,511 QPS** (3,486–3,518), **116× brute force** in the same run (30.3 QPS,
timed on the first 1,000 queries); 0.996 at ef 200, 1,583 QPS, 52×. Recall and distance counts identical to the
first build and across all three runs. Brute force spends 33 ns per distance (sequential scan), HNSW 195 ns (random
access): 686× fewer distances buy 116×.

