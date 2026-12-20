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
  recall@10 within 0.02 of the one-thread build. (The graphs do differ: 176 / 560 / 851 / 1,580 of 6,000 layer-0
  lists at 2 / 4 / 8 / 16 threads.)
- m = 2 (many layers, many entry-point changes) on 8 threads, 3 rounds: the checker passes.
- Crowded small graphs: 400 points, 16 threads, 40 rounds, each checked (the cases above come up often).
- Bad input changes nothing (sizes, an id twice, ids already present, a non-finite row); an empty batch; a
  batch of one into an empty index; 0 threads.
- The whole suite under ThreadSanitizer, in CI.

PLANTS_TABLE

## Measured

BUILD_TABLE

## Consequences

- The SIFT-1M build drops from minutes to about a minute; gate B6's hnswlib / FAISS comparison can build each
  configuration several times.
- Parallel builds differ run to run: recall and unreachable counts are reported per build, not fixed numbers.
- Not done: inserting while searching (still excluded); a Python `add_many` (next, with the comparison).
