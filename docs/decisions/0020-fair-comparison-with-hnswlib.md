# 20. Comparing with hnswlib: matched, single-threaded, interleaved, and the gap taken apart

Date: 23 Jan 2027 (done 20 Dec 2026) · Status: accepted

**Later changes** (the decision below is kept as it was made): the remaining gap:
[ADR 0023](0023-avx2-distance-kernels.md) AVX2 kernels, [ADR 0026](0026-sift1m-comparison.md) the SIFT-1M comparison,
[ADR 0028](0028-prefetching.md) prefetching; [ADR 0029](0029-why-behind-hnswlib.md) explains what is left.

## Context

A speed claim against another library is only worth what its method is worth. hnswlib is the reference HNSW
implementation, so it is the natural yardstick, and the easiest comparison to get wrong: it uses all cores by
default, it is compiled for the build machine's CPU, its parameters have slightly different names, and our
Python side runs in WSL2 (ADR 0018), a virtual machine whose timings are noisier than Windows'. ADR 0017's rules
(separate processes, interleaving, medians and ranges, pinning) were written for the C++ bench on Windows; this
ADR says how they carry over, and what was measured to decide.

## Decision

1. **Compare recall-vs-QPS curves over an efSearch sweep, read at equal recall** (ANN-Benchmarks). Alternative: a
   single (recall, QPS) point, rejected: it can be chosen to flatter either library, and ef means slightly
   different things in two different graphs.
2. **Matched settings from one committed file** (`bench/compare_config.json`): the same float32 arrays, M 16,
   efConstruction 200, efSearch 10–160, k 10, seed value 42 (different generators, so the graphs differ anyway).
3. **One thread each, enforced and recorded.** hnswlib gets `set_num_threads(1)` and `num_threads=1` (its default
   is all 16 cores); the thread count goes into every result row and a test requires 1.
4. **The same batch call** (all 100 queries per call) for both, so Python's per-call cost is paid alike.
   Alternative: one query per call, rejected: it would largely time Python.
5. **Only queries timed**, after one untimed warm-up pass per ef, over passes repeated for ≥ 1 s; build time
   reported apart.
6. **5 runs, each a separate process, order rotating** (A B C, B C A, ...); medians, min–max ranges.
7. **Pinning stays, but it is not relied on in WSL2.** Measured (four sets of 5 runs, pinned and unpinned
   alternating, `docs/results/wsl2-spread`): single runs spread 15–27% pinned and 10–23% unpinned (median per-ef
   spread), so pinning didn't reduce noise: `taskset` pins a virtual CPU, and Hyper-V still moves it between
   physical cores. Medians of 5 repeated within about ±5% across the four sets; absolute QPS moved ~15% in a later
   session. So: claim ratios measured within one interleaved session; claim nothing smaller than the spread.
8. **Take the gap apart by measurement, not by story.** hnswlib's setup.py adds `-march=native`; it honours
   `HNSWLIB_NO_NATIVE=1`. `bench/install_hnswlib_nonative.sh` builds that variant, and checks the machine code
   (446 instructions using AVX registers in the default build, 0 in this one, 0 in ours); `compare.py` runs it as
   a third library and refuses to run if a library's module was loaded from the wrong build.

## Consequences

- Result (SIFT-small, WSL2, commit 4bf0a3c, `docs/results/compare-siftsmall`): recall equal within 0.005 at each
  ef; hnswlib 2.9–3.3× vsearch's QPS (2.75–3.3× across the day's seven sets); AVX accounts for 1.2–1.3×,
  hnswlib without AVX is still 2.3–2.5× faster. The remainder is not yet explained: candidates are SSE distances,
  memory layout and prefetching. Gate B5 (SIMD distances) tests the first; the README says no more than this.
- The README's Windows table and these WSL2 numbers are not comparable; the README says so next to both.
- `bench/plot.py` draws the figure from a committed results folder with one command; each library keeps a fixed
  colour; the image carries dataset, settings, runs, CPU, OS, compiler and commit.
- 13 tests cover the harness and the plot (run order, pinning, timing loop, median and range, thread count,
  build checks, the drawn figure); planted bugs: 11 in session 5, 9 in session 6, all caught.
- Not covered: other datasets and sizes (200k clustered, 1M), multi-threaded search, memory use. CI runs the harness
  and plot tests (ADR 0021), not the timings: those are taken in WSL by the method above.
