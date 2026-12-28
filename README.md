# Vector search engine (HNSW, C++)

[![ci](https://github.com/prakashkumariitg/vector-search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/prakashkumariitg/vector-search-engine/actions/workflows/ci.yml)

An approximate nearest-neighbour search library in C++20, written from scratch around an HNSW graph index (Malkov
& Yashunin, 2016) and checked against exact brute-force search at every step. Python bindings, AVX2 distance
kernels, concurrent search, parallel build, int8 quantization and deletes; measured against hnswlib and FAISS.

## At a glance

| | |
|---|---|
| **Search, SIFT-1M** (1M × 128, recall@10 0.974 at efSearch 80) | **3,541 QPS on one thread, 23,760 on 16**; p99 483 µs on one thread |
| **Against hnswlib and FAISS** (same data, parameters and threads; at equal recall) | One thread: **level with hnswlib** (within 7% either way over two runs), FAISS up to 8% faster. 16 threads: **2–4% ahead of hnswlib** in both runs, FAISS 12–23% ahead |
| **What closed the gap** | From ~3× behind hnswlib: AVX2 kernels, then prefetching found with `perf` (1.31–1.42×; cache lines from RAM −67%) |
| **Scaling** (8 cores, 16 threads) | Search 6.7× on 16 threads (prefetching left SMT less to hide); build 8.1× (SIFT-1M in 93 s) |
| **int8 quantization** | Re-ranking 20 keeps float32 recall: 1.33–1.52× faster on 16 threads; codes only: index 674 → 308 MiB |
| **Deletes** (tombstones) | 0 deleted ids ever returned; 6–14% slower at equal recall with 10% deleted |
| **Checked by** | 179 C++ and 120 Python tests; CI on GCC, Clang (ASan + UBSan, TSan) and MSVC, each also on the scalar kernel; planted bugs for every feature; every gate re-run from fresh clones, and every benchmark here by one script |

One laptop: AMD Ryzen 7 7435HS (8 cores, 16 MB L3), 24 GB; the comparison runs in WSL2 Ubuntu from Python, one
batch call per pass. Ratios measured within one interleaved run are the robust numbers; absolute QPS drifts ±20%
between sessions. **Every benchmark in this README was re-run on 28 Dec from a fresh clone by one script**
(`scripts/reproduce_all.sh`, in WSL2; raw outputs in [docs/results/reproduce-20261228](docs/results/reproduce-20261228));
where a number moved, both runs are shown, and the few one-off numbers not re-run are dated here and listed in the
B-final retrospective. Gates passed, each with its evidence from fresh clones:
[B-MVP](docs/retrospective-b-mvp.md), [B4](docs/retrospective-b4.md), [B5](docs/retrospective-b5.md),
[B6](docs/retrospective-b6.md), [B7](docs/retrospective-b7.md), [B8](docs/retrospective-b8.md),
[B-final](docs/retrospective-b-final.md).

## Demo

`python examples/demo.py` (SIFT-small; about 4 seconds) builds an index on one thread and on all of them, searches
at four efSearch values against exact answers, shows int8 codes 4× smaller, deletes every query's nearest
neighbour and 10% more, and saves, loads and rejects a damaged file. Every line it prints is a claim it checks: it
exits 1 if one fails, and CI runs it on generated data. The script for the 2-minute video: [docs/demo.md](docs/demo.md).

## Architecture

```mermaid
flowchart TB
  subgraph PY["Python module (pybind11)"]
    PI["vsearch.Index<br/>zero-copy numpy, GIL released,<br/>reader-writer lock"]
    PQ["vsearch.ScalarQuantizer"]
  end
  subgraph LIB["C++ library: include/vsearch, src"]
    H["HnswIndex<br/>add, add_many · search, search_many<br/>quantize · remove · save, load · check"]
    G["LayeredGraph<br/>flat link arrays per layer"]
    LV["level generator<br/>P(level ≥ l) = M^-l"]
    NS["neighbour selection<br/>(the paper's heuristic)"]
    S["search_layer<br/>beam search, prefetching,<br/>accept filter for deletes"]
    VP["VisitedPool<br/>one table per concurrent search"]
    Q["ScalarQuantizer<br/>int8 codes"]
    D["distance dispatch<br/>(chosen once at start-up)"]
    K1["AVX2 kernels"]
    K2["scalar kernels<br/>(bit-identical)"]
    IO["save / load<br/>binary format v1"]
    C["graph_check<br/>8 invariant rules"]
    BF["BruteForceIndex<br/>exact answers: the referee"]
  end
  subgraph MEAS["Measuring"]
    BENCH["vsearch_bench<br/>(tools/bench.cpp)"]
    SCR["scripts/, bench/<br/>A/B runners, studies, perf,<br/>hnswlib and FAISS comparison"]
  end
  PI --> H
  PQ --> Q
  H --> G & LV & NS & S & Q & IO & C
  S --> VP
  S --> D
  NS --> D
  Q --> D
  D --> K1 & K2
  IO --> C
  BENCH --> H & BF
  SCR --> BENCH & PI
  classDef hot stroke-width:3px
  class H,S,VP,D,K1 hot
```

Thick borders: the search path, where the time goes (ADR 0027). Every part is used through `HnswIndex`. The beam
search (a template over how links are stored and how distance is computed) and neighbour selection are tested alone
and shared with the flat NSW index, the earlier design kept for comparison; the invariant checker reads only the
graph. The AVX2 kernels are the only code compiled for AVX2, so one
binary runs on any x86-64 CPU. Loading runs the invariant checker, so a corrupt file fails before it's searched.

## How a search works

```mermaid
flowchart TD
  Q["query vector"] --> EP["entry point<br/>(top layer: a few nodes)"]
  EP -->|"greedy walk, ef = 1:<br/>move to the closest neighbour until none is closer"| UP["layers 2, 1<br/>(each ~1/M of the layer below)"]
  UP -->|"the closest node found<br/>becomes the start below"| L0["layer 0: every vector<br/>beam search keeping the efSearch best"]
  L0 --> R["top k results, closest first"]
```

Each vector gets a random top layer (P(layer ≥ l) = M⁻ˡ). Insert runs the same descent, then links the new node to
up to M diverse neighbours on each of its layers (paper Algorithm 4), trimming neighbours' lists that overflow.
Bigger efSearch: higher recall, more distance computations.

## Usage

From [`examples/quickstart.cpp`](examples/quickstart.cpp), which CI compiles and runs as a test:

```cpp
#include "vsearch/hnsw_index.hpp"

vsearch::HnswIndex index(/*dim=*/kDim, vsearch::Metric::kL2, {.m = 16, .ef_construction = 200});
for (vsearch::VectorId id = 0; id < 1000; ++id) index.add(id, random_vector());
auto hits = index.search(query, /*k=*/10, /*ef=*/40);  // closest first: hits[i].id, hits[i].distance

index.save(path);                              // writes a .tmp file, then renames it over the target
auto loaded = vsearch::HnswIndex::load(path);  // throws vsearch::FormatError on a damaged file
```

Smaller `distance` is always closer: squared L2, the negated inner product, or 1 − cosine. `BruteForceIndex` has
the same `add` / `search` interface and gives exact answers. Also: `add_many(ids, vectors, threads)`,
`search_many(queries, k, ef, threads)`, `quantize()` with `set_rerank(R)`, `drop_float_vectors()`, `remove(id)`.

Python (built in WSL2 by `scripts/setup_wsl.sh`):

```python
import numpy as np, vsearch                      # build/ on sys.path (scripts/setup_wsl.sh builds it)

index = vsearch.Index(dim=128, metric="l2", m=16, ef_construction=200)
index.add(np.arange(len(base)), base, num_threads=0)  # base: float32 (n, 128); 0: all hardware threads
ids, distances = index.search(queries, k=10, ef=40)  # int64 / float32, shape (nq, 10), closest first
index.remove(np.array([3, 7]))                   # deleted ids are never returned again
index.save("sift.vsh")                           # the C++ format: vsearch_bench --load-index reads it too
index = vsearch.Index.load("sift.vsh")           # vsearch.FormatError (a ValueError) for a bad file
```

Inputs must be float32 and C-contiguous, or `ValueError` says how to fix them; a batch is checked whole before
anything is added; results are padded with id −1 / distance inf when the index has fewer than k vectors. The Python
answers are tested bit-for-bit equal to the C++ index's ([ADR 0019](docs/decisions/0019-python-api-contract.md)).
Inputs are read in place (no copy, tested by comparing addresses) and results are new numpy-owned arrays. `add` and
`search` release the GIL, so other Python threads keep running; a reader-writer lock takes its place (searches run
in parallel, an add runs alone, and a waiting add goes ahead of searches that arrive after it).
`python/vsearch_tools.py` reads and writes `.fvecs` / `.ivecs` and computes `recall_at_k` as the C++ bench does.

## Against hnswlib and FAISS: profiling and prefetching

`bash bench/profile_search.sh` (Linux / WSL2, perf; no root) measures counters per query and samples with call
stacks on SIFT-1M at efSearch 80, one thread ([ADR 0027](docs/decisions/0027-profiling-search.md); results with a
flamegraph in [docs/results](docs/results/profile-sift1m-20261223)).

- **Before:** IPC 0.46, 9,709 cache lines from RAM per query; the distance function took 67% of search time, ~3/4 of
  it on the instruction after each vector's first load (skid): waiting for the vector, not computing.
- **So search now prefetches** ([ADR 0028](docs/decisions/0028-prefetching.md)): the new neighbours of an expanded node
  are collected first and all their vectors requested (8 cache lines each) before any distance. Answers are
  bit-identical. **SIFT-1M 1.31–1.42× faster** at the same recall; **IPC 0.75, 3,184 lines from RAM** (−67%). The
  B-final re-run: 1.33–1.39×; IPC 0.76, 3,185 lines.
- **Against hnswlib and FAISS now** (one thread, equal recall): on 23 Dec hnswlib was **1.02–1.07×** and FAISS
  **1.00–1.08×** faster (before prefetching: 1.30–1.45× and 1.43–1.51×). In the B-final re-run, hnswlib **0.96–1.01×**
  and FAISS **0.97–1.05×**: vsearch's QPS reproduced within 2.5%, hnswlib's fell 6–10% with the same binary, byte for
  byte. So vsearch is **level with hnswlib, within 7% either way**. Its p99 latency at ef 80 is the lowest of the
  three in both runs (471 and 483 µs).

![Recall vs QPS on SIFT-1M, one search thread, with prefetching](docs/compare-sift1m-1thread-prefetch.png)

The comparison: the same data, M 16, efConstruction 200, the same efSearch sweep and k, the same threads for every
library, one batch call per pass from Python, warm-up first, each library in its own process, 3 interleaved runs
([ADR 0026](docs/decisions/0026-sift1m-comparison.md); configs `bench/compare_sift1m.json`,
`bench/compare_sift1m_16threads.json`; equal recall by `python bench/compare.py --equal-recall FOLDER`). Every library
builds on 16 threads. Raw outputs: [one thread](docs/results/compare-sift1m-1thread-prefetch),
[16 threads](docs/results/compare-sift1m-16threads-prefetch); the B-final re-run in
[docs/results/reproduce-20261228](docs/results/reproduce-20261228). The same comparison before prefetching, and on
SIFT-small before the AVX2 kernels: [docs/history.md](docs/history.md).

### Why vsearch is (and isn't) behind hnswlib and FAISS

Measured with the same counters on all three libraries, each searching its own saved SIFT-1M index on one thread
([ADR 0029](docs/decisions/0029-why-behind-hnswlib.md); `python bench/profile_libraries.py`):

| per query, efSearch 80 (28 Dec) | vsearch | hnswlib | FAISS |
|---|---:|---:|---:|
| instructions | **507k** | 351k | 293k |
| cache lines waited for from RAM | **3,187** | 8,245 | 8,787 |
| IPC | **0.75** | 0.54 | 0.44 |
| cycles | 675k | 656k | 670k |

- **One thread, level with hnswlib (within 7% either way over two runs) and up to 8% behind FAISS at equal
  recall:** vsearch executes **44–73% more instructions** per query, and waits on RAM **2.6–2.8× less** (whole-vector
  prefetching); the two nearly cancel. (hnswlib's and FAISS's counts reproduced to 0.01%; vsearch's rose 1% since 23
  Dec, from the int8 and delete checks added to search.)
- **16 threads, at equal recall: 2–4% *ahead* of hnswlib, 12–23% behind FAISS** (chart:
  [docs/compare-sift1m-16threads-prefetch.png](docs/compare-sift1m-16threads-prefetch.png)). With two threads per core,
  the core hides memory waits itself, so instruction count matters more: FAISS executes the fewest.
- **Where the extra instructions are** (sampled): a kernel-dispatch check and a wrapper on every distance call, a heap
  comparator and a neighbour-list lookup that aren't inlined. Fixing those is the next experiment, not yet a result.

## Distance kernels: where the speed comes from

Distances run one of two kernels, chosen at start-up: **AVX2** (8 floats per instruction, 4 accumulators) if the
CPU and OS support it, else a **scalar** kernel that adds in exactly the same order, so both give bit-identical
results (tested on 3,612 cases; CI runs the whole suite under each). Only one source file is compiled for AVX2, so
the same binary runs on any x86-64 CPU. Three kernels timed the same way (pinned, interleaved, 3 runs; identical
recall and distance counts):

| QPS, WSL2 (28 Dec) | old loop (1 accumulator) | 32-lane scalar | AVX2 | AVX2 ÷ old | the same on Windows (20 Dec) |
|---|---:|---:|---:|---:|---:|
| SIFT-small brute force | 867 | 2,216 | 4,485 | **5.2×** | 5.6× |
| SIFT-small HNSW, ef 20, recall 0.980 | 17,512 | 28,352 | 40,003 | **2.3×** | 2.55× |
| SIFT-1M HNSW, ef 80, recall 0.974 | 1,623 | 1,892 | 2,628 | **1.6×** | 1.82× |

About half the SIFT-small gain is independent accumulators, not AVX2 (scalar ÷ old is 2.56× on brute force on both
platforms). At 1M the total is smaller: cache misses. The variants with the new kernels run with prefetching off
(`--prefetch 0`), as the old code had none; otherwise prefetching's 1.3–1.4× would be counted as the kernels'.
**The two platforms differ:** the same code is 16–26% slower on SIFT-1M in WSL2 than on Windows (MinGW GCC 14.2), and
the AVX2 step there is smaller (1.36–1.44× at 1M against 1.51–1.57×). So the Windows run's larger AVX2 step at 1M than on
SIFT-small (1.52× vs 1.43×), an open question since 20 Dec, didn't reproduce in WSL2 (1.36–1.44× vs 1.41–1.42×). Data
and method: [docs/results/kernels-20261220](docs/results/kernels-20261220) (Windows),
[docs/results/reproduce-20261228](docs/results/reproduce-20261228) (WSL2); [ADR 0023](docs/decisions/0023-avx2-distance-kernels.md).

## SIFT-1M in detail

The full SIFT-1M (1,000,000 × 128, 10,000 queries), M 16, efConstruction 200, AVX2 kernel, prefetching, one thread,
in WSL2 (GCC 15.2), 28 Dec: 3 separate runs, pinned, interleaved, each building its own index (CPU load 6–10%).

| efSearch | recall@10 | QPS, median (min–max) | µs / query | distances / query | vs brute force |
|---:|---:|---:|---:|---:|---:|
| 20 | 0.838 | 10,320 (10,312–10,355) | 97 | 544 | 356× |
| 40 | 0.927 | 6,350 (6,340–6,358) | 158 | 862 | 219× |
| 80 | **0.974** | **3,659** (3,640–3,673) | 273 | 1,457 | **126×** |
| 120 | 0.988 | 2,598 (2,594–2,612) | 385 | 2,014 | 90× |
| 200 | 0.996 | 1,665 (1,664–1,671) | 601 | 3,046 | 57× |

- **Recall and distances per query are identical to the first run** (20 Dec, on Windows with GCC 14.2, before
  prefetching): the same graph, built by another compiler on another OS. QPS is only 1.04× that run's at ef 80
  (3,511): prefetching's 1.3–1.4× is largely offset by WSL2 being slower than Windows at random memory access (see
  "Distance kernels").
- **Build 745 s** (737–745), single thread (576 s on Windows). **Memory: 707 B per vector** in the index (512 of it
  the vector); the process peaks at 1.25 GB with the dataset loaded. Saved index 588 MiB, loaded in 3.9 s with
  identical answers.
- Brute force (same run): 29.0 QPS, timed on the first 1,000 queries (a pass of all 10,000 takes ~6 minutes).
- A distance costs 34 ns in brute force's sequential scan but 188 ns in HNSW's random walk through 512 MB: 686×
  fewer distances buy 126×.
- Data checked against the official ground truth on sampled queries (`tests/test_sift1m.cpp`); get it with
  `bash scripts/download_sift1m.sh`. Raw outputs: [docs/results/reproduce-20261228](docs/results/reproduce-20261228)
  (`sift1m-detail/`); the 20 Dec run in [docs/history.md](docs/history.md);
  [ADR 0022](docs/decisions/0022-sift1m-data-and-first-build.md).

## Concurrent search

`index.search_many(queries, k, ef, threads)` searches a block of queries on several threads; each answer equals
`search` exactly. Searches only read the index; each borrows its own visited table from a small pool. SIFT-1M,
same saved index, 3 interleaved runs per thread count (unpinned; identical recall and distances for every count),
28 Dec in WSL2, with prefetching:

| threads | ef 40 (recall 0.927) | ef 80 (0.974) | ef 200 (0.996) |
|---:|---:|---:|---:|
| 1 | 6,315 QPS | 3,599 QPS | 1,659 QPS |
| 4 | 3.30× | 3.28× | 3.28× |
| 8 (one per core) | 4.95× | 4.94× | 4.80× |
| 16 (two per core, SMT) | **6.73×** (42,502 QPS) | **6.67×** (24,002 QPS) | **6.52×** (10,817 QPS) |

- Below linear on 8 cores, and **+35–36% from SMT**. Before prefetching (20 Dec, on Windows) 16 threads gave 7.7–8.0×
  and SMT +46–48%: a thread that prefetches waits less on memory, so the core's second thread has less waiting to
  fill. Throughput on 16 threads still rose (22,902 → 24,002 QPS at ef 80); the old table is in
  [docs/history.md](docs/history.md). Clock speed falling as more cores work is a likely part; not measured.
- Latency on one thread, each query timed alone, ef 80: **p50 276 µs, p99 424 µs**.
- The pool replaced a `thread_local` table, which crashed MinGW builds when threads exited (reproduced in 20 lines
  without this project's code); it costs nothing measurable (−0.5%, inside the noise).
- ThreadSanitizer runs the whole suite in CI. A planted lost-update race passed the answer checks 7 times in 10;
  TSan reported it every time.
- Raw outputs: [docs/results/reproduce-20261228](docs/results/reproduce-20261228) (`threads/`); reproduce with
  `python scripts/thread_scaling.py --load-index FILE`; [ADR 0024](docs/decisions/0024-concurrent-search.md).

## Parallel build

`index.add_many(ids, vectors, threads)` adds a batch: one thread allocates every node first (so nothing moves while
threads run), then N threads link them, with a lock per link list (striped: 65,536 mutexes) taken one at a time,
and a lock for the entry point. With one thread the index is byte-identical to calling `add` in order. SIFT-1M, M 16,
efConstruction 200, 3 builds per thread count, interleaved, 28 Dec in WSL2:

| build threads | build time | speed-up | recall@10 at ef 80 | unreachable nodes |
|---:|---:|---:|---:|---:|
| 1 | 751 s | 1.00× | 0.9744 | 3 |
| 4 | 225 s | 3.34× | 0.9742 | 13–19 |
| 8 (one per core) | 133 s | 5.63× | 0.9741–0.9743 | 24–32 |
| 16 (SMT) | **93 s** | **8.10×** | 0.9740–0.9741 | 40–49 |

- Parallel builds differ run to run (linking order depends on timing), so the checks are the invariant checker,
  recall close to the one-thread build, and ThreadSanitizer. The quality cost is small and measured: −0.0004
  recall at 16 threads; unreachable nodes 0.005% (the checker reports them; serial builds have a few too).
- On Windows (20 Dec) the same builds took 650 s and 83 s (7.79×): WSL2 is slower at the random memory access a build
  does, more so on one thread, so its speed-up is higher (the old table: [docs/history.md](docs/history.md)).
- The locks cost **+8%** on one thread (pinned A/B on SIFT-small, 20 Dec; not re-run: it needs the code from before
  the parallel build).
- Planted bugs: three races (TSan caught all; the tests alone caught two of them only 1 time in 5) and two logic
  bugs, duplicate and self links (caught by the checker on a crowded-graph stress test; TSan can't see them).
- Raw outputs: [docs/results/reproduce-20261228](docs/results/reproduce-20261228) (`build-threads/`); reproduce with
  `python scripts/build_scaling.py`; [ADR 0025](docs/decisions/0025-parallel-build.md).

## int8 scalar quantization

Each value stored in one byte instead of four: per dimension, 255 equal steps over the training range
([ADR 0030](docs/decisions/0030-round-2-scalar-quantization.md)). First measured alone, by brute force
(`python bench/quantization_study.py`), recall@10 against the exact top 10:

| dataset | codes only | re-rank best 20 with float32 |
|---|---:|---:|
| SIFT-1M (10,000 queries) | 0.9890 | 0.9994 (exact float32: 0.9992, ties) |
| synthetic floats (100k, clustered Gaussian) | 0.9699 | 1.0000 |

128 bytes per vector instead of 512. Even SIFT, whose values are whole numbers, loses 1.1% with codes alone: the gap
between the 10th and 11th neighbours is often smaller than the rounding. Re-ranking 2k candidates recovers it.

**In the graph** (`index.quantize()`, `set_rerank(R)`; `vsearch_bench --quantize --rerank R`;
[ADR 0031](docs/decisions/0031-quantized-graph-search.md)): SIFT-1M, one thread, ef 80:

| | float32 | codes only | codes, re-rank 20 |
|---|---:|---:|---:|
| recall@10 | 0.9740 | 0.9657 | **0.9739** |
| QPS ÷ float32 (ef 40 / 80 / 200), 28 Dec | 1 | 1.07 / 1.11 / 1.07× | 1.00 / 1.06 / 1.04× |

Re-ranking 20 gives float32 recall (to within 0.0006 at every ef). But on one thread on SIFT-1M, **little or no
speed-up**: re-ranking measured 0.97–1.06× over four runs (0.97–0.98× when first measured, 23 Dec), codes only
1.00–1.11×. Neither the floats (512 MB) nor the codes (128 MB) fit in the 16 MB L3. Where it pays ([ADR 0032](docs/decisions/0032-codes-only-and-where-int8-pays.md),
`scripts/quantization_ab.py`), QPS ÷ float32 with re-ranking 20, recall equal to float32:

| | codes fit in L3? | re-rank 20 |
|---|---|---:|
| clustered 100k, 1 thread (ef 20 / 40 / 100) | yes (12 MB; floats 49 MB don't) | **1.14 / 1.15 / 1.17×** (earlier runs: 1.15 / 1.20 / 1.20×, 1.08 / 1.25 / 1.22×) |
| SIFT-1M, 1 thread (ef 40 / 80 / 200) | no | 1.04 / 1.05 / 1.05× (earlier: 1.00 / 1.02 / 1.01×) |
| SIFT-1M, **16 threads** (ef 40 / 80 / 200) | no, but 16 threads share the memory | **1.37 / 1.42 / 1.47×** (earlier: 1.38 / 1.42 / 1.52×, 1.33 / 1.41 / 1.43×) |

Measured 28 Dec (B-final); the earlier runs are B8 session 3 and gate B8.

**Codes only** (`drop_float_vectors()`, `--drop-floats`): SIFT-1M index 674 → **308 MiB**, recall 0.9740 → 0.9657 at
ef 80; search-only (no adds, no re-ranking, no save).

## Deletes (tombstones)

`index.remove(id)` / `Index.remove(ids)`: the vector is never returned again, but its node stays in the graph as a
road for other searches ([ADR 0033](docs/decisions/0033-tombstone-deletes.md); `bench/delete_study.py`). SIFT-1M,
one thread, recall against the truth recomputed over the vectors left:

| | 10% deleted | 30% deleted |
|---|---:|---:|
| deleted ids returned (10,000 queries × 7 ef) | 0 | 0 |
| recall@10 at ef 80 (before: 0.9740) | 0.9774 | 0.9838 |
| QPS ÷ before, at equal recall 0.93–0.99 (28 Dec) | 0.86–0.92× (first run 0.87–0.94×) | 0.83–0.89× (0.84–0.89×) |

Recall rises at the same efSearch because the search runs until it holds efSearch *live* results: more work. So the
cost is compared at equal recall. Memory isn't reclaimed, and `save` refuses while anything is deleted (format v1
has no deletion marks).

## How it's checked

- **Brute force is the referee:** with efSearch ≥ n the graph search must equal it exactly (tested); SIFT-small's
  official ground truth is reproduced (same distance at all 10,000 ranks; the 18 differing ids are exact ties).
- **Invariant checker** (`HnswIndex::check()`, 8 rules plus reachability) after every build in the tests and inside
  every load; the bench refuses to report numbers from a graph that fails it.
- **Planted bugs** for every feature: break the code on purpose, confirm a test fails, restore. Survivors became
  new tests (recorded in the ADRs).
- **Recall floor** (`tests/test_recall_floor.cpp`), on all three compilers: generated clustered data (4,000 × 32,
  bit-identical on every toolchain, checksum-tested), recall@10 at efSearch 10 / 24 / 40 must stay above the
  measured value minus a margin of about twice the spread healthy graphs show (ADR 0021). It catches efSearch
  ignored, links trimmed, efConstruction ignored and simple selection in place of the heuristic.
- **CI on every push** (warnings are errors): GCC; Clang with ASan + UBSan; Clang with ThreadSanitizer, including
  tests where 8 threads search one index and must get the single-threaded answers; MSVC; each of those also forced
  to the scalar kernel. A Python job builds the module and runs pytest on Linux (the SIFT-small tests skip there,
  as in the C++ jobs; they run in WSL). A last job checks formatting and the docs.
- **The docs are checked like code** (`python scripts/check_docs.py`, in CI): every relative link and repository
  path in the Markdown exists, and the ADRs are numbered without gaps and all listed below
  ([ADR 0034](docs/decisions/0034-docs-checked-like-code.md)).
- **Every gate re-run from fresh clones** of this repository on Windows and WSL2, with only committed scripts;
  numbers that didn't reproduce are reported next to the originals (the retrospectives). At B-final, one script
  re-ran every benchmark in this README ([ADR 0035](docs/decisions/0035-one-script-reproduces-everything.md)).

## Known limits

- **Nothing larger than SIFT-1M, and one laptop:** unpinned runs varied ~20%; pinned, 1–7% on SIFT-small, up to
  ~25% on 200k; absolute QPS drifts ±20% between sessions. Speed-ups within one interleaved run and distance counts
  are the robust numbers.
- **hnswlib and FAISS:** on one thread vsearch is level with hnswlib (within 7% either way over two runs) and up to
  8% behind FAISS at equal recall on SIFT-1M; on 16 threads it is 2–4% ahead of hnswlib and 12–23% behind FAISS.
  The cause is instruction count (ADR 0029).
- **The platform matters:** the same code is 16–26% slower on SIFT-1M in WSL2 than natively on Windows (kernel A/B,
  prefetching off, 28 Dec). Numbers are compared only within one platform; the current ones are all WSL2.
- **AVX2 only:** no FMA (left out so both kernels stay bit-identical) and no AVX-512 (this CPU has none).
- `search_many` starts its threads per call: costly for small batches (100 queries at ef 20: 4 threads gave 1.5×).
- **No search during inserts.** Searches run concurrently, and `add_many` builds in parallel, but not both at once
  (the Python module enforces it with a reader-writer lock; its `add(..., num_threads=N)` is `add_many`).
- **Deletes are tombstones:** memory isn't reclaimed (rebuild to compact), and an index with deletions can't be
  saved. **int8 codes aren't saved** either (quantize again after loading); a codes-only index is search-only. Both
  wait for a format v2.
- **Inner product** leaves short vectors poorly linked (measured: 58 of 1,500 unreachable); prefer cosine.
  **Duplicates:** ≥ 2M identical vectors form a closed island (dedupe on insert).
- **Loading reads the whole file into memory** (peak ≈ 2× the file); memory-mapping is the next step at scale.

## Build, test and reproduce

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

With sanitizers (GCC/Clang): add `-DVSEARCH_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug`. Tests that need SIFT-small are
skipped when `data/` is absent (as in CI).

**Python side** runs in WSL2 Ubuntu ([ADR 0018](docs/decisions/0018-python-side-in-wsl2.md)): inside WSL,
`bash scripts/setup_wsl.sh` installs the build packages, clones into `~/vector-search-engine`, creates `.venv` from
the pinned `python/requirements.txt`, builds the C++ library and the Python module, and runs every C++ and Python
test. It exits non-zero if any step fails. `bash scripts/test_python_asan.sh` runs the Python tests against a module
built with AddressSanitizer and UBSan.

```sh
./scripts/download_siftsmall.sh                 # SIFT-small (5 MB) into data/, verified by SHA-256
bash scripts/download_sift1m.sh                 # SIFT-1M: a 168 MB download, 577 MB unpacked
python scripts/make_clustered.py                # 200k clustered set with exact truth (needs numpy)
python scripts/run_results.py                   # the first results table (docs/history.md), 3 runs each
```

**Every number at once:** inside the WSL clone, `bash scripts/reproduce_all.sh` (about 5 hours on a quiet machine)
runs each results section's script with the arguments its numbers were made with, plus every test and sanitizer
build, into `results/reproduce-YYYYMMDD/`; `--list` shows the 21 steps and the section each one feeds. It refuses a
clone with local changes, checks the data by SHA-256 and the CPU load before every timed step, and can be stopped
and resumed ([ADR 0035](docs/decisions/0035-one-script-reproduces-everything.md)).

Single runs: `./build/vsearch_bench --index hnsw --ef 10,20,40` (it prints its compiler and build type first, and
warns if the build isn't optimised). `--save-index FILE` / `--load-index FILE` skip rebuilding; `--m 8,16,32 --efc
100,200` sweeps parameters; `--index nsw` and `--selection simple` give the earlier designs for comparison;
`--quantize --rerank R`, `--drop-floats` and `--build-threads N` as above. Each results section names its script;
the comparison with hnswlib and FAISS needs `bash bench/install_hnswlib_nonative.sh` once in WSL.

## Design decisions

Each big choice has a short record in [`docs/decisions/`](docs/decisions/); a later change is noted at the top of the
record it amends. C++20, CMake and GoogleTest (0001), exact search as ground truth (0002), a strict .vecs loader
and a pinned dataset (0003), how recall and speed are measured (0004), beam search (0005), the flat NSW graph
(0006), random levels and the layered graph (0007), HNSW insert and search (0008, 0009), the visited table (0010),
the selection heuristic (0011), the invariant checker (0012), metrics and edge cases (0013), the design summary
and Gate B2 (0014), flat link layout (0015), save / load (0016), reporting results (0017), the Python side in WSL2
(0018), the Python API (0019), the comparison with hnswlib (0020), the recall floor and Python CI (0021), SIFT-1M
data and the first build (0022), AVX2 kernels (0023), concurrent search (0024), parallel build (0025), the SIFT-1M
comparison with hnswlib and FAISS (0026), profiling search with perf (0027), prefetching (0028), why vsearch is
behind hnswlib and FAISS (0029), round 2: int8 scalar quantization (0030), searching the graph on codes (0031),
codes only and where int8 pays (0032), tombstone deletes (0033), the docs checked like code (0034), one script
reproduces every number (0035).

## Structure

| Path | What it holds |
|---|---|
| `include/vsearch/` | Public headers |
| `src/` | Implementation (the AVX2 kernels alone in `src/distance_avx2.cpp`) |
| `tests/` | GoogleTest tests |
| `tools/` | `bench.cpp` (the benchmark, `vsearch_bench`) and `reference_search.cpp` (answers the Python tests must equal) |
| `examples/` | `quickstart.cpp` (the README's usage example) and `demo.py` (the video's tour), both run as tests |
| `python/` | The Python module (pybind11), `vsearch_tools.py` (fvecs / ivecs, recall@k) and the Python tests |
| `bench/` | The hnswlib and FAISS comparison (`compare.py`, its settings, `plot.py`), perf profiling, the quantization and delete studies |
| `scripts/` | Datasets (download, generate), WSL setup, the A/B and scaling runners, the docs check, `reproduce_all.sh` |
| `docs/results/` | Raw outputs behind the numbers in this README |
| `docs/decisions/` | Design decisions (ADRs) |
| `docs/results.md`, `docs/history.md` | Early results with the full method; measurements this README has replaced, with their dates |
| `docs/retrospective-*.md` | Each gate's evidence from fresh clones, and what was learnt |
| `docs/demo.md` | The 2-minute demo video's script |
