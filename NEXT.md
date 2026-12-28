# Restart note

- **Last state (20 Dec, February session 6, gate B6 part 3):** SIFT-1M vs hnswlib and FAISS done: Python
  `num_threads` (add_many / search_many), compare.py with FAISS, threads, latency, equal-recall table; configs
  `bench/compare_sift1m*.json`; results `docs/results/compare-sift1m-{1thread,16threads}`, plots in `docs/`.
  At equal recall: hnswlib 1.3–1.45× / FAISS 1.45–1.5× faster on one thread, 1.15× / 1.4× on 16. ADR 0026.
- **Gate B6 passed (20 Dec)** at `fb8a52c`: `docs/retrospective-b6.md`. The SIFT-small comparison re-run with
  AVX2: `docs/results/compare-siftsmall-avx2` (hnswlib 1.19–1.42×, was ~3×).
- **B7 session 1 (23 Dec): profile done.** `bench/profile_search.sh` -> `docs/results/profile-sift1m-20261223`,
  ADR 0027: IPC 0.46, 9,709 lines from RAM per query, distance 67% of time (~3/4 of it waiting for the vector's
  first line), visited table 12%, no software prefetch.
- **B7 session 2 (23 Dec): prefetching done.** ADR 0028: two passes in `search_layer`, 8 lines per vector by
  default; SIFT-1M 1.31–1.42× faster, IPC 0.75, RAM lines −67%; hnswlib now 1.02–1.07× faster, FAISS 1.00–1.08×.
  Results: `docs/results/prefetch-ab-20261223`, `profile-sift1m-prefetch8`, `compare-sift1m-1thread-prefetch`.
- **B7 session 3 (23 Dec): the gap explained.** ADR 0029, `bench/profile_libraries.py`: vsearch 502k instructions
  per query vs hnswlib 351k / FAISS 293k, but 3,197 RAM waits vs 8,292 / 8,703. 16 threads: 2–4% ahead of hnswlib,
  FAISS 1.18–1.23× ahead. README section "Why vsearch is (and isn't) behind hnswlib and FAISS".
- **Gate B7 passed (23 Dec)** at `2311411`: `docs/retrospective-b7.md` (instructions per query reproduced to 0.01%,
  the A/B to within its range, TSan 155 / 155).
- **B8 session 1 (23 Dec): round 2 chosen, the quantizer.** ADR 0030: int8 scalar quantization + re-rank.
  `ScalarQuantizer` (8 C++ tests, 5 planted bugs caught: one only by UBSan), Python binding (3 tests),
  `bench/quantization_study.py`: brute-force recall@10 codes only 0.989 (SIFT-1M) / 0.970 (synthetic), re-rank 20 →
  0.9994 / 1.0000.
- **B8 session 2 (23 Dec): HNSW search on codes.** ADR 0031: `quantize()`, `set_rerank(R)`, the AVX2 code kernel
  (bit-identical to scalar and to decode-then-l2), bench `--quantize --rerank R`, `scripts/quantization_ab.py`.
  SIFT-1M ef 80: recall 0.9740 / 0.9658 / 0.9740 (float / codes / re-rank 20); QPS 1.00–1.03× codes only, 0.97–0.98×
  re-rank 20: no speed-up (prefetching took the memory win). 8 tests, 6 plants caught; 171 C++ tests.
- **B8 session 3 (23 Dec): codes only, and where int8 pays.** ADR 0032: `drop_float_vectors()` (search-only),
  `--drop-floats`, `quantization_ab.py --configs/--variants/--threads`, clustered 100k set. Re-rank 20 at float recall:
  1.15–1.20× (100k, codes fit L3), 1.38–1.52× (SIFT-1M, 16 threads), ~1.0× (SIFT-1M, 1 thread). Codes only: SIFT-1M
  673 → 307 MiB. 1 test, 6 plants (5 caught, 1 not a bug).
- **B8 session 4 (23 Dec): tombstone deletes.** ADR 0033: `remove(id)`, the accept filter in `search_layer` (stop
  only with a full live beam), rule 8 with tombstones, save refuses, Python `Index.remove`, `bench/delete_study.py`.
  SIFT-1M 10% deleted: 0 returned, recall ef 80 0.9740 → 0.9775, QPS 0.87–0.94× at equal recall. 7 tests (179 C++),
  7 plants caught.
- **Gate B8 passed (27 Dec)** at `6ddce5b`: `docs/retrospective-b8.md`. Fresh clones: brute-force study identical; 0
  deleted ids returned; equal-recall delete cost 0.88–0.91×; 16-thread re-rank 20 1.33–1.43×; TSan and `-march=x86-64-v3`
  179 / 179. The 100k one-thread ratio varied (1.08–1.25×); README reports both.
- **B-final session 2 (27 Dec): README, architecture diagram, ADRs.** ADR 0034: `scripts/check_docs.py` in CI
  (links, repository paths, ADR numbering and the README list; 11 tests, 11 plants caught; git-ignored files count as missing; a file that doesn't exist yet is written as plain text, not code); the README current first
  with the headline numbers and a Mermaid architecture diagram; replaced measurements in `docs/history.md`; "Later
  changes" notes in 12 amended ADRs. 179 C++ and 115 Python tests (at the time).
- **B-final session 3 (27 Dec): demo and CV bullets.** `examples/demo.py` (SIFT-small, ~4 s; checks every claim it
  prints; 5 tests, 7 plants caught plus 1 equivalent mutant); `docs/demo.md` (the 2-minute video script); CV bullets
  in the OneDrive project-B folder (not in this repository). A tenth stale README statement fixed (Python's
  `add(num_threads=N)` is `add_many`). 179 C++ and 120 Python tests.
- **B-final session 1 and gate B-final (28 Dec): every number re-run.** `scripts/reproduce_all.sh` (ADR 0035): 21
  resumable steps from a fresh WSL2 clone, unattended 00:48–05:54; outputs `docs/results/reproduce-20261228`, verdicts
  `docs/retrospective-b-final.md`. Deterministic numbers identical across compilers; 2 timed comparisons outside
  tolerance, both reported (vs hnswlib on one thread: now level, within 7% either way; int8 in the graph on one
  thread: 0.97–1.06x over four runs); the Windows tables re-measured in WSL2 (search on 16 threads 6.5–6.7x with
  prefetching; build 93 s, 8.1x; WSL2 16–26% slower than Windows at random access). The kernel A/B now runs with
  prefetching off (`9a1331b`). **Gate B-final passed** except the video. Feature freeze.
- **Next (yours):** record the 2-minute video from `docs/demo.md`; then B-live (18 Jul): a live change in under 20
  minutes (change M and re-run the benchmark, or add a distance metric with tests).
- **WSL:** `cd ~/vector-search-engine && bash scripts/setup_wsl.sh`; every number: `bash scripts/reproduce_all.sh` (~5 h); comparison: `bash bench/install_hnswlib_nonative.sh`
  once. From Windows: `wsl.exe -d Ubuntu --exec bash FILE`. Commit before running in WSL; re-run
  `scripts/test_python_asan.sh` whenever Python tests are added.
- **Open:** why WSL2 is 16–26% slower than Windows at random access (nested paging is a guess); brute recall 0.999 on the first
  1,000 queries (ties, by the sampled test; not checked per query); 3 unreachable layer-1 nodes; greedy descent at
  scale; dedupe on insert; format v2. Run clang-format before committing. SIFT-1M index: `data/sift/sift-m16-efc200.vsidx`.
