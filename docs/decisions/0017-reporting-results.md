# 17. Reporting results: every number checkable

Date: 30 Dec 2026 (done 16 Dec) · Status: accepted

## Context

The README had grown day by day: a dozen tables, each measured under different conditions (some at 100% CPU load
from other processes, some with the old link layout, some with simple neighbour selection), with the caveats
scattered through the text. A reader couldn't tell which numbers describe the current code, how they were taken,
or how much they vary. A results table is a claim; if one number turns out to be from a debug build or a single
lucky run, a reviewer stops trusting all of them.

## Decision

- **Every speed number comes with:** hardware (CPU, cache, RAM), OS, compiler and version, flags, build type, thread
  count, dataset, parameters, k, **recall@10 on the same row**, **distances per query** (exact and
  machine-independent), how it was timed, the number of runs and their **min–max range**.
- **Repeats are separate processes, not passes.** Passes inside one process share allocation addresses, clock state
  and caches, so they agree too well. `scripts/run_results.py` runs each configuration 3 times as separate
  processes, **interleaved** (A B C D, A B C D, ...), so a burst of background load hits every configuration
  instead of one. Each run itself reports the median of 5 timed passes after one warm-up pass.
- **Each run is pinned to one logical CPU** (default 2; core 0 takes most interrupts), with `start /affinity` on
  Windows and `taskset` on Linux. Measured on a quiet machine: unpinned runs varied 21%, pinned 2%.
- **Median across runs, with min–max.** The best run flatters; the mean is dragged by one bad run.
- **Machine state is recorded.** CPU load is sampled before every run and written into each raw log; runs started
  above 25% are flagged. Numbers taken on a busy machine are not published as results (the Day 15 lesson: two
  loaded runs gave two wrong conclusions).
- **The bench prints what built it** (compiler and version, NDEBUG, optimised or not, ASan) as its first line, and
  warns on stderr if timings can't be representative. A saved output then says how its numbers were made.
- **Recall is never shown without speed, nor speed without recall.** Speed-ups over brute force are stated at a
  recall, and with the note that our brute force is scalar (a SIMD one is ~3× faster).
- **README v0 is short:** what it is, a diagram of the search path, one headline table with its method, how to
  reproduce, known limits, how correctness is checked. Everything measured day by day moves to `docs/results.md`
  under "Development measurements", kept with its original caveats: the history explains the design, but it
  doesn't describe the current code.
- **Known limits are written by us,** each with what would address it, before a reviewer finds them.

## Measured (16 Dec; full tables in `docs/results.md`)

The same SIFT-small configurations, three ways on one day:

| Condition | Brute force QPS (range) | HNSW ef 20 QPS (range) | HNSW ÷ brute |
|---|---|---|---|
| Another session's load test running (CPU 1–71% at starts) | 740 (17%) | 12,206 (35%) | 16.5 |
| Quiet (1–16%), unpinned | 810 (19%) | 17,033 (21%) | 21.0 |
| Quiet, pinned (used) | 709 (1%) | 14,738 (2%) | 20.8 |

- The first full run overlapped another session's load test: discarded. Recall and distance counts were still
  identical in every run, loaded or not: only time moves.
- Quiet but unpinned still varied ~20%. Ruled out: background load (3–6%), and heat (a run after a 2.5-minute
  200k build was no slower than one before it; the CPU performance counter averages all 16 logical CPUs, so it
  couldn't show one busy core). Pinning alone brought 5 alternating pairs from 21% to 2%.
- Pinned medians are lower (CPU 2 boosts less than the cores Windows prefers), but the speed-up ratio is
  unchanged: absolute QPS depends on the core, **ratios and distance counts don't**.
- Left open: one 200k run was ~20% faster at everything including its build; reported in the range, not dropped.

Headline: at recall@10 0.980 on SIFT-small, 14,738 QPS, 21× brute force (302 vs 10,000 distances); at 0.987 on
200k, 6,306 QPS, 185× brute force (423 vs 200,000 distances).

## Amended at Gate B-MVP (Day 18): timed passes must be long enough

A pass over 100 queries at ~10,000 QPS lasts ~10 ms, too short to time reliably on this laptop. With 5 such passes,
a pinned A/B of the flat layout even showed the wrong sign; with 101 passes (~1 s per row) it was faster in 9 of
9 row-pairs. `run_results.py` now uses 101 passes for every HNSW row (brute force passes already last 0.1–3 s), and
the README's HNSW numbers were re-run with it. Rule: work out how long one timed interval lasts before trusting it.

## Consequences

- One command reproduces the README: `python scripts/run_results.py` (~10 minutes, or about 1 with `--skip-200k`).
- Results from other machines can be compared on distances per query even when times differ.
- Raw logs are kept out of git (`results/` is ignored); the summary goes into `docs/results.md` by hand, with the
  date and conditions.
