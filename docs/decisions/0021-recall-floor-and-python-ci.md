# 21. A recall floor on every compiler, and the Python tests in CI

Date: 27 Jan 2027 (done 20 Dec 2026) · Status: accepted

## Context

The C++ tests check structure (invariants, save / load, exact search at efSearch ≥ n), not search quality: a change
can keep every invariant and still make search worse. The recall tests that use SIFT-small skip in CI (the data
isn't committed), so CI had no quality check at all. The Python tests ran only in WSL.

## Decision

1. **A recall floor test, `tests/test_recall_floor.cpp`, on GCC, Clang and MSVC.** Clustered data generated in the
   test (4,000 base and 200 query vectors, 32 dims, 40 overlapping clusters, data seed 7), exact ground truth from
   brute force, HNSW with m 12, efConstruction 100, seed 42. About 1 s in Release; no download.
2. **The data is bit-identical on every toolchain, and a test checks it** (FNV-1a over the IEEE bits). It is made
   from raw `std::mt19937_64` output (specified by the standard) in fixed-point integers, converted to float once.
   Rejected: `std::normal_distribution` (implementation-defined: different numbers on libstdc++ and MSVC),
   Box-Muller (`std::log` / `std::cos` may round differently), and float arithmetic, which we tried first: GitHub's
   GCC 15.2 defines `__FMA__` / `__AVX2__` by default (shown in the CI log), fused `a * b + c` and produced
   different data than GCC 15.2 in WSL, Clang 21 and MSVC. Reproduced exactly with `-march=x86-64-v3`, gone with
   `-ffp-contract=off`; integers have no rounding to fuse.
3. **Floors, not exact values; the margin follows the measured spread.** Measured recall@10 at efSearch 10 / 24 /
   40: 0.8505 / 0.956 / 0.982. Index seeds 1–4 on the same data land at most 0.0135 / 0.004 / 0.002 below seed 42,
   so the margins are about twice that: 0.025 / 0.008 / 0.005. A flat margin of 0.02 was tried first and let a real
   regression through (row 3 below). A second test requires recall at ef 40 to beat ef 10 by more than 0.05.
   `DISABLED_SeedSweep` re-measures the spread; a floor moves only with new measurements, stated in the commit.
4. **A fifth CI job builds the Python module (Python 3.14, pinned packages) and runs pytest on Linux.** The SIFT-small
   tests skip there and `-rs` lists them; the random-data parity tests (byte-identical files with C++, per-query
   equality) and the threading tests run.

## Consequences

Planted regressions (recall@10 at ef 10 / 24 / 40; healthy 0.8505 / 0.956 / 0.982):

| Regression | Recall | Floor test | Other C++ tests failing |
|---|---|---|---|
| efSearch ignored (beam = k) | 0.8505 / 0.8505 / 0.8505 | caught | 5 |
| new node linked to M/2 neighbours | 0.7805 / 0.914 / 0.9515 | caught | 5 |
| over-full lists trimmed to half the cap | 0.834 / 0.943 / 0.975 | caught (a flat 0.02 margin missed it) | 5 |
| simple selection instead of the heuristic | 0.877 / 0.9525 / 0.976 | caught, barely (floor 0.977 at ef 40) | 3 |
| efConstruction ignored (beam = m) | 0.752 / 0.8945 / 0.9315 | caught | 6 |
| no greedy descent through the upper layers | 0.8435 / 0.9545 / 0.9805 | not caught | 1 |

- The last row is a scale effect: on 4,000 points a beam started at the entry point finds its way almost as well.
  A test on larger data would show it; another test already catches it.
- CI: 131 C++ tests (one disabled sweep), 79 Python tests, five jobs. The floors held on all three compilers,
  including GCC with FMA, so recall was not sensitive to last-bit differences here.
- The timing-based Python tests (GIL pause, add starvation) now run on shared CI runners; they are written relative
  to each call's own duration, which keeps them robust. A flaky failure is to be investigated, not re-run.
