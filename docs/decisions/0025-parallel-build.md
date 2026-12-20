# 25. Parallel build: allocate first, striped list locks, an entry-point lock

Date: February session 5, toward gate B6 (done 20 Dec 2026) · Status: accepted

## Context

Gate B6 asks for a parallel build. Insert writes the graph that other inserts are searching: a new node's links,
a back-link on each chosen neighbour, trims of overfull lists, sometimes the entry point; and `add_node` grows
(moves) the arrays every view points into. The single-threaded SIFT-1M build takes 576 s.

## Decision

`HnswIndex::add_many(ids, vectors, threads)`, in two phases (hnswlib's design, adapted):

- **Phase A, one thread:** check every vector and id first (a bad row or id leaves the index unchanged; ids may
  not repeat within the batch), then add every node, vector and id, drawing levels in order exactly as `add` would.
  Nothing grows after this, so no thread ever sees an array move. `add_node` makes a taller node the entry point
  at once; the old entry point is put back, because a node may become the entry point only once it is linked.
- **Phase B, N threads:** each takes the next node from an atomic counter and links it like `insert` (greedy
  descent, then a beam search and linking on each of its layers), with three kinds of protection:
  - **a lock per link list, striped:** 65,536 mutexes, node n uses n mod 65,536. A list is copied under its lock
    before search reads it, and changed only under its lock. Fixed memory (a `std::mutex` is 40–80 bytes, as
    much as a node's links); two nodes sharing a lock only wait a little more.
  - **never two list locks at once:** linking X and Y is "lock X, append, unlock; lock Y, append, unlock", so no
    lock cycle and no deadlock.
  - **an entry-point lock:** an insert reads (entry, top layer) under it; a node taller than the current top keeps
    it for its whole insert and then becomes the entry point (rare: ~5 in a million at M 16).
- **Cases serial insert never met,** handled because the checker forbids them: two nodes linked at the same time can
  pick each other (append only if not already present: no duplicate links); another thread may link to a node
  before that node searches, so its own search can find it (it is removed from its own candidates: no self-links);
  others may append to a node's list while it links (trim after every append, under the lock: caps kept).
- **One thread is the old algorithm:** `add_many(…, 1)` gives an index byte-identical to `add` in order.
- Bench `--build-threads N`; `scripts/build_scaling.py` builds with each thread count, interleaved.

Not chosen: one mutex per node (memory: as much as the links); a lock-free graph (much harder to get right, and
the measured lock cost is small); per-thread sub-graphs merged at the end (changes the algorithm, and merging is
its own research problem).

## Tests (`tests/test_parallel_build.cpp`)

- One thread is byte-identical to `add` in order, for L2 and cosine, continuing an index that already has nodes.
- 2, 4, 8, 16 threads on 6,000 clustered points: the checker passes, the levels are the same (layer sizes equal),
  and recall@10 at ef 32 is at least 0.742, the worst of 12 serial seeds. **First version was wrong:** it required
  recall within ±0.02 of the one-thread build, a number I'd called "the seed spread" without measuring it. CI's
  TSan job, on a slower 4-core runner, got 0.822 against 0.8015 at 16 threads and failed (no race reported).
  Measured since: recall across 12 serial seeds is 0.742–0.847 (spread 0.105, about the same at ef 64 and 128:
  some seeds give worse graphs on this clustered data), while parallel builds at one seed vary about ±0.02 either
  way. The claim is "no worse than an unlucky serial seed", so the check is one-sided against that floor. (The graphs do differ: 176 / 560 / 851 / 1,580 of 6,000 layer-0
  lists at 2 / 4 / 8 / 16 threads.)
- m = 2 (many layers, many entry-point changes) on 8 threads, 3 rounds: the checker passes.
- Crowded small graphs: 400 points, 16 threads, 40 rounds, each checked (the cases above come up often).
- Bad input changes nothing (sizes, an id twice, ids already present, a non-finite row); an empty batch; a
  batch of one into an empty index; 0 threads.
- The whole suite under ThreadSanitizer, in CI.

**Planted bugs** (each run under TSan in WSL, GCC 15; then 5 runs of the tests without TSan):

| Plant | TSan | Tests alone |
|---|---|---|
| Appending a link without the list's lock | 19 reports | 5 / 5 |
| Copying a list for search without its lock | 46 reports | **1 / 5** |
| A taller node releases the entry-point lock | 2 reports | **1 / 5** |
| No "already linked" check (duplicates) | 0 (not a race) | 4 / 5 (the checker) |
| No self filter (self-links) | 0 (not a race) | 5 / 5 (the checker; 2 / 5 before the crowded-graph test was added) |

TSan and the checker cover each other: the races mostly give right answers, and the logic bugs aren't races.

## Measured

`docs/results/build-threads-20261220`: SIFT-1M, M 16, efConstruction 200, Windows, GCC 14.2, AVX2; 3 builds per
thread count, interleaved, unpinned; CPU load before runs 0–8%.

| build threads | build s, median (min–max) | speed-up | unreachable nodes | recall@10 ef 80 |
|---:|---:|---:|---:|---:|
| 1 | 650.3 (639.0–1,011.0) | 1.00× | 3 / 3 / 3 | 0.9744 (all 3) |
| 4 | 191.0 (190.3–213.6) | 3.41× | 13 / 16 / 12 | 0.9742 (all 3) |
| 8 (one per core) | 125.2 (125.1–125.3) | 5.19× | 25 / 23 / 23 | 0.9741–0.9742 |
| 16 (SMT) | **83.4** (83.0–84.1) | **7.79×** | 43 / 35 / 37 | 0.9740–0.9741 |

- **The 1,011 s build** was the first of the session and ran while the laptop's 5-minute sleep timer was still on
  (a keep-awake request started 2 minutes before it ended); the other two one-thread builds took 639 and 650 s.
  It is kept in the raw files and the range; the median doesn't depend on it.
- **One thread reproduces the serial build:** recall identical at every ef and the same 3 unreachable nodes, as
  the byte-identity test says.
- **Quality cost of parallelism, small and measured:** recall@10 at ef 80 drops 0.0004 at 16 threads (0.9744 →
  0.9740); ef 200 0.9956 → 0.9955. Unreachable nodes rise from 3 to 35–43 of 1,000,000 (0.004%), growing with the
  thread count. A likely cause, not tested: nodes linked at the same moment can't find each other, so some start
  with fewer good incoming links, which neighbours' trims later remove. The checker reports them; no rule forbids
  them (serial builds have a few too).
- **The locks on one thread:** pinned A/B on SIFT-small, 7 interleaved pairs: `add()` 1.378 s median, `add_many`
  on one thread 1.487 s: **+7.9%**. (Across sessions at 1M: 645 vs 576 s, +12%, drift included.)
- **Against the predictions (written in the lesson first):** lock cost +10–20% → **+8%**; 8 threads 4–5× →
  **5.2×**; 16 threads 6–7× → **7.8×**; SIFT-1M in ~90 s → **83 s**; recall within ±0.002 → **−0.0004**. Build
  scales about like search did (5.4× / 8.0×), slightly less on 8 threads: the same memory-bound walk, plus locks.
- Against the serial `add()` build recorded with the full method (576 s, another session): **6.9× faster**.

## Consequences

- The SIFT-1M build drops from minutes to about a minute; gate B6's hnswlib / FAISS comparison can build each
  configuration several times.
- Parallel builds differ run to run: recall and unreachable counts are reported per build, not fixed numbers.
- Not done: inserting while searching (still excluded); a Python `add_many` (next, with the comparison).
