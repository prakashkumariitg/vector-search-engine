# 29. Why vsearch is (and isn't) behind hnswlib and FAISS

Date: B7 session 3 (23 Dec 2026) · Status: accepted

## Context

Gate B7 asks for "why we are X% below hnswlib" in the README, from the profiling story. After prefetching
(ADR 0028) the one-thread gap at equal recall is 2–7% to hnswlib and 0–8% to FAISS. Every counter so far was
measured on vsearch only; explaining a difference needs the same counters on the other libraries.

## Decision

- **`bench/profile_libraries.py`** measures counters per query for all three libraries the same way: each SIFT-1M
  index (M 16, efConstruction 200, 16 build threads) built once and saved, then one process per (library, event
  group) loads it, runs a warm-up pass and 5 counted passes of 10,000 queries on one thread pinned to one CPU. The
  counters are on only around those passes: `perf stat --delay=-1 --control=fifo:CTL,ACK`, the worker writing
  `enable` / `disable` into the FIFO, so nothing needs subtracting.
- The 16-thread comparison (ADR 0026's config) re-run with prefetching.
- vsearch's instructions sampled by function (`perf record -e instructions:u`).

## Measured

`docs/results/profile-libraries-20261223` (commit 3963dc5). Per query, efSearch 80 (recall 0.974 / 0.974 / 0.978):

| | vsearch | hnswlib | FAISS |
|---|---:|---:|---:|
| QPS while counting | 3,530–3,533 | 3,478–3,519 | 3,562–3,563 |
| cycles | 690,154 | 679,096 | 667,394 |
| **instructions** | **502,196** | 351,489 | 292,807 |
| **IPC** | **0.73** | 0.52 | 0.44 |
| **lines waited for from RAM** | **3,197** | 8,292 | 8,703 |
| lines brought by software prefetch | 6,753 | 1,948 | 158 |
| lines brought by the hardware prefetcher | 6,684 | 9,734 | 7,965 |
| L1 data cache miss rate | 11.9% | 14.6% | 13.6% |

**One thread: two opposite differences that nearly cancel.** vsearch executes **43% more instructions** than hnswlib
and **71% more** than FAISS, but waits on RAM **2.6× less** (it prefetches whole vectors; hnswlib prefetches one line,
FAISS almost none). The cycles end up within 3%.

**Where vsearch's instructions go** (`vsearch-instructions.md`): within search, distance ~47% (about 155
instructions per distance for 128 dimensions, including a kernel-dispatch check, `active()`, on every call and a
wrapper), the inlined search loop ~32%, the heaps ~10% (`closer`, the comparator with its id tie-break, is not
inlined), neighbour-list lookup ~8% (`slot_of`, not inlined).

**16 search threads, at equal recall** (`docs/results/compare-sift1m-16threads-prefetch`,
`docs/compare-sift1m-16threads-prefetch.png`; QPS ratio to vsearch):

| recall@10 | hnswlib, before prefetching | **hnswlib, now** | FAISS, before | **FAISS, now** |
|---:|---:|---:|---:|---:|
| 0.90 | 1.17× | **0.96×** | 1.35× | **1.18×** |
| 0.95 | 1.15× | **0.96×** | 1.40× | **1.21×** |
| 0.97 | 1.14× | **0.96×** | 1.37× | **1.19×** |
| 0.99 | 1.14× | **0.98×** | 1.39× | **1.23×** |

vsearch is now **2–4% faster than hnswlib** on 16 threads; FAISS is 1.18–1.23× faster. A likely reading (not tested):
16 threads on 8 cores share each core in pairs (SMT), so while one waits for memory the other runs; hiding latency
in software counts for less and instruction count for more, which favours FAISS (fewest instructions).

**Predictions (written in the lesson) vs results:**
- hnswlib executes 10–20% fewer instructions → **30% fewer** (vsearch +43%).
- hnswlib waits on RAM about as much, maybe 5–10% less → **wrong: 2.6× more** (it prefetches one line per vector).
- FAISS similar memory, more instructions → **wrong on instructions: fewest of the three**.
- 16-thread gap to hnswlib about 1.05× → **reversed: vsearch 2–4% faster**.

## Consequences

- **The README's answer:** on one thread vsearch is 2–7% behind hnswlib and 0–8% behind FAISS at equal recall, and
  the reason is no longer memory: it executes 43–71% more instructions per query, which its better prefetching
  almost hides. On 16 threads it is 2–4% ahead of hnswlib and 18–23% behind FAISS.
- **Next levers, from the evidence (none tested yet):** decide the distance kernel once per search instead of per
  call; inline the heap comparator and the neighbour-list lookup; 16-bit visited marks (2 MB instead of 4).
- The SIFT-small comparison and its hnswlib-nonative curve are unchanged (they predate this and need no update).
