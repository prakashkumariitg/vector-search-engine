# 10. Epoch-marked visited table, exact link capacities, and the first parameter sweep

Date: 23 Dec 2026 (done 14 Dec) · Status: accepted; **per-list link allocation is superseded by ADR 0015** (flat
slots). The visited table stands; its 1.8× speed-up was re-measured at Gate B-MVP: 1.95× pinned.

**Later changes** (the decision below is kept as it was made): [ADR 0024](0024-concurrent-search.md) replaced search's
`thread_local` table with a pool (`thread_local` crashed MinGW builds when threads exited).

## Context

Day 9 left an open question: an HNSW search spent ~350 ns per distance computation, brute force ~125 ns.
Day 10's job was the parameter sweep, which needs a memory figure too.

## Decision

- **Measured first.** Three hypotheses: cache misses (H1), the `unordered_set` of visited nodes (H2), heaps and
  bookkeeping (H3). H1: random vs sequential rows cost 164 vs 143 ns per distance; SIFT-small (5 MB) fits the 16 MB
  L3, so only ~15%. H2: an epoch-array copy of `search_layer` in a scratch build, interleaved 3× with the original:
  **78 → 42 µs at ef 10, 167 → 94 µs at ef 40 (1.8×)**, identical results and distance counts. H3: the remaining
  ~40 ns per distance.
- **`VisitedTable`**: one 32-bit mark per node and an epoch. `start()` bumps the epoch, so every node is unvisited
  without touching any mark; on wrap-around (2^32 searches) the marks are zeroed once. Grows on demand.
- **Where it lives (thread safety):** `search` is `const` and may run on several threads, so it uses a
  `thread_local` table. Insertion (single writer) uses a member. Alternative considered: the caller passes a
  scratch object to `search`: more explicit, but changes every call site and the public API; revisit if
  thread-pool searches (gate B6) need control over it. `search_layer` takes the table as a parameter, with an
  overload that makes a fresh one (tests, one-off use).
- **Memory accounting** counts container capacities (`HnswIndex::memory()`), not a formula. It showed slack:
  vectors 839 B/node instead of 512 (growth by doubling) and links 170 B/node for 103 B used (a list that reached
  33 kept a 64-slot buffer). Fixed: **`reserve(n)`** and each link list allocated once at cap + 1:
  **10.67 → 7.04 MiB**, build 3.3 → ~2.9 s.
- **Bench sweep:** `--m` and `--efc` take lists; per (M, efC): build time, memory by part, efSearch table, and the
  fastest efSearch reaching recall@k ≥ 0.95.

## Consequences

- Planted bugs: start() not advancing the epoch, first_visit never saying "seen" (both caught by many tests),
  and wrap-around not clearing marks. The last one **survived my first wrap test**: after the wrap the old mark
  (0xFFFFFFFF) never equals the new epoch (1). The real danger is a mark left at epoch 1 that matches again;
  reaching that honestly takes 2^32 searches, so a test hook sets the epoch, and the test now catches it.
- Sweep (SIFT-small): efConstruction 100 / 200 / 400 give the same recall at every M (saturated; Day 8 saw the
  same in link quality). M = 16 reaches 0.95 at ef 20 (311 distances), M = 32 at ef 10 (341).
- **M = 8 hits a hard ceiling of 0.939:** 661 layer-0 nodes unreachable (islands, only 7 without in-links); the 61
  missed true neighbours at ef 2000 are exactly the unreachable ones. A target for the Day 11 heuristic.
- **M = 32's plateau at 0.99 was one query** whose whole beam converged in the wrong region until ef 200. Lesson:
  check per-query results, not only the mean, with 100 queries.
- Timing: the machine was at 100% CPU (other processes) during the sweep; µs are upper bounds with up to ±40%
  spread. Distance counts and interleaved A/B comparisons are the reliable evidence. Re-time quietly at Gate B2.
