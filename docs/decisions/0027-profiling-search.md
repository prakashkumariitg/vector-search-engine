# 27. Profiling search with perf: where the time goes

Date: B7 session 1 (23 Dec 2026) · Status: accepted

## Context

At equal recall on SIFT-1M, hnswlib is 1.3–1.45× and FAISS 1.45–1.5× faster than vsearch on one thread
(ADR 0026). My explanation was memory: hnswlib stores each node's vector next to its links and prefetches the next
neighbours. The gap narrowing to 1.15× on 16 threads fits that, but it is a guess. Gate B7 asks for a profile, and
for one optimisation chosen from it.

## Decision

`bench/profile_search.sh` (Linux / WSL2, perf 7.0) profiles search on SIFT-1M at efSearch 80, M 16, efConstruction
200, one thread pinned to one CPU, from a saved index:

- **Counters per query by subtraction:** each event group runs twice, 11 and 1 passes over the 10,000 queries, and
  (A − B) / 100,000 is one query. Loading the index, reading the files and the latency pass cancel out. Six Zen 3
  core counters per group, so nothing is multiplexed. SIFT-small (5 MB, fits in L3) the same way, for contrast.
- **Samples with call stacks** from a second build with `-fno-omit-frame-pointer -g` (`build-prof`; the release build
  stays as measured): self time per function inside `HnswIndex::search`, the hot instructions of the distance
  function, a flamegraph (Brendan Gregg's scripts).
- **No root:** user-space counters and samples (`:u`, `--user-callchains`) work at the default
  `perf_event_paranoid` = 2; plain `-g` was refused. `perf.data` is written in `build-prof`: perf cannot write it
  to a Windows drive from WSL. It is deleted afterwards (the folded stacks keep what the summaries need).
- `bench/profile_summary.py` does the arithmetic (tested: `python/tests/test_profile_summary.py`).

## Measured

`docs/results/profile-sift1m-20261223` (commit 1197419; Windows load 5% before and 11% after the run).

**Counters per query, efSearch 80:**

| | SIFT-1M (512 MB of vectors) | SIFT-small (5 MB) |
|---|---:|---:|
| instructions | 435,542 | 266,886 |
| cycles | 941,616 (the other group: 936,450) | 205,387–253,182 |
| **IPC** | **0.46** | 1.05–1.30 |
| distances computed | 1,456 | 770 |
| L1 data cache miss rate | 12.2% | 10.7% |
| **lines the program waited for from RAM** | **9,709** | 163 |
| lines brought from RAM by the hardware prefetcher | 10,795 | 644 |
| lines brought by software prefetch | **0** | 0 |

**Where the time goes** (self time inside search; 93% of all samples are inside it):

| | Share | Predicted (in the lesson, before measuring) |
|---|---:|---:|
| distance (`l2_squared_avx2` with its inlined intrinsics and `reduce`) | **67.3%** | 50–65% |
| visited table (`first_visit`) | **12.3%** | 5–10% |
| heap operations (`closer`, push / pop, `pop_back`) | ~9% | 10–15% |
| neighbour-list lookup (`slot_of`) | 4.2% | under 10% |

**Inside the distance function** (`distance-annotated.txt`): one instruction holds most of the samples:

```
vsubps (%rax),%ymm0,%ymm0    ; loads the first 32 bytes of the neighbour's vector
sub    $-128,%rax            ; ~72-74% of the function's samples (two profiles)
...
vsubps -0x20(%rax),%ymm0,... ; the second cache line of the 128-byte step
vmulps %ymm0,%ymm0,%ymm0     ; ~11%
```

A pointer increment cannot cost that: it is the instruction after the load, where the sample lands while the CPU
waits for the line (skid). So roughly **three quarters of the distance time, about 45–50% of all search time, is
waiting for the vector to arrive from RAM**; the arithmetic is a few percent.

**Reading it.**
- **IPC 0.46 on SIFT-1M against 1.05–1.30 on SIFT-small with the same code:** the difference is memory. SIFT-1M
  needs 9,709 lines from RAM per query; SIFT-small 163.
- **The hardware prefetcher is busy (10,795 lines) but cannot help where it matters:** it follows sequential
  addresses inside a vector, but cannot know which vector the graph visits next. That is software prefetching's job:
  the neighbour list is known before the distances are computed.
- **The visited table costs more than predicted:** one 32-bit epoch mark per node is 4 MB for SIFT-1M (a quarter of
  the 16 MB L3), read at random, and the vectors streaming through L3 evict it. (Corrected in B7 session 2: the first
  version of this ADR said 1 byte per node, 1 MB; `VisitedTable` stores `uint32_t` marks.)
- **Clock:** cycles ÷ time gives ~2.4–2.5 GHz in these runs (this laptop's single-core clock in its current power
  mode, not the 4.5 GHz boost), so a ~90 ns trip to RAM is ~220 cycles.

**Under load, for contrast:** the same script with Task Manager open (Windows load 51–59%): identical instructions,
**+51% cycles** (IPC 0.29), 11,606 lines from RAM. The shares of time barely moved (distance 66.8%, visited 12.0%).
That run was discarded; the counters were re-run on a quiet machine.

## Consequences

- **The optimisation for B7: software prefetching in `search_layer`.** Before computing the distances of a
  candidate's neighbours, prefetch their vectors (and visited bytes), so the loads overlap instead of queueing one at a
  time. Expected: fewer demand lines from RAM, more software-prefetch lines, higher IPC, and QPS up by a clearly
  measurable amount (to be predicted in the next lesson and measured with the same harness, plus `bench/compare.py`).
- If prefetching closes little of the gap, the next candidate is the layout (vector and links in one block).
- Re-run `bash bench/profile_search.sh` after each change: the counters say whether the change did what it was meant
  to, not only whether QPS moved.
- Profile only on a quiet machine, and check that the two groups' cycles agree.
