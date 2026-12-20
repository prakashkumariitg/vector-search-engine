# Gate B6 and retrospective notes (concurrency and the SIFT-1M comparison)

Date: 28 Mar 2027 in the plan; done 20 Dec 2026. Commit checked: `fb8a52c`, from fresh clones of the public
repository: Windows (C++, both datasets downloaded by the scripts) and WSL2 (set up by `scripts/setup_wsl.sh` alone,
Python, ThreadSanitizer, the comparison). **B6 is the minimum version and safe stopping point.**

## Gate B6: every item with its evidence

| # | Item (PLAN.md) | Evidence | Result |
|---|---|---|---|
| 1 | Parallel build (per-node locks) | In the Windows clone: `add_many` on 16 threads built SIFT-1M in **85.0 s** (committed 83.4 s); all 8 graph rules hold; recall@10 0.9267 / **0.9739** / 0.9955 at ef 40 / 80 / 200 (serial build 0.9271 / 0.9744 / 0.9956; inside the seed spread, ADR 0025). The 6 parallel-build tests pass, including one thread = byte-identical to `add` | ✅ |
| 2 | Concurrent search | `search_many` on 16 threads in the clone: **22,882 QPS** at ef 80 (committed 22,902), recall 0.9741; the concurrency tests (identical answers for any thread count, both index types) repeated **20 times: 0 failures** (the MinGW `thread_local` bug failed 16 of 20) | ✅ |
| 3 | ThreadSanitizer in CI | CI job "clang, ThreadSanitizer" green on `fb8a52c`. Independently in the WSL clone with **GCC's** TSan: 150 / 150 tests, **0 reports**, 0 warnings | ✅ |
| 4 | Fair SIFT-1M benchmark against hnswlib and FAISS `IndexHNSWFlat`: same threads, same sweep, warm cache, configs committed | `bench/compare_sift1m.json`, `bench/compare_sift1m_16threads.json` and both results folders are in the clone; FAISS 1.16.1 installed from `requirements.txt` by the setup script. A short re-run from the clone (1 run, one search thread): recall within **0.0016** of the committed run in all 21 (library, ef) rows; equal-recall ratios hnswlib 1.28–1.42×, FAISS 1.46–1.52× (committed 1.30–1.45×, 1.43–1.51×) | ✅ |
| 5 | Recall-QPS Pareto plot, p50/p99 | `docs/compare-sift1m-1thread.png`, `-16threads.png` regenerated from the committed CSVs in the clone: **byte-identical** (and the SIFT-small plot). p50 / p99 in `summary.csv` and ADR 0026: 428 / 719 µs at ef 80; the Windows clone's bench gave 300 / 585 µs (MinGW, outside Python) | ✅ |
| 6 | All tests and CI green | Windows clone: 0 warnings, 150 / 150 without data and with both datasets. WSL clone: 0 warnings, 150 C++, **94 Python**. CI on `fb8a52c`: six jobs green | ✅ |

**Gate B6 passed**, 98 days ahead of the planned 28 Mar.

**Also done, promised at B5:** the SIFT-small comparison re-run with our AVX2 kernel (3 runs, `docs/results/compare-siftsmall-avx2`):
at equal recall hnswlib is **1.19× (recall 0.95) to 1.42× (0.995)** faster, against **~3×** before the kernels;
hnswlib built without `-march=native` is level with us (1.00–1.21×). The old result stays as history.

**Nothing failed to reproduce.** Build time matched this time (85.0 against 83.4 s), unlike B5's 21%: a 16-thread
85-second build is less exposed to drift than a 10-minute single-core one.

## Retrospective notes (February sessions 4–6)

### What went well

- **Correctness before speed, by construction:** TSan in CI from the first concurrent commit; three plants in the
  search session and five in the build session, each caught (TSan, the invariant checker, or answer checks).
- **One thread = byte-identical** gave `add_many` an exact reference, the same trick as AVX2 against scalar.
- **Predictions first:** scaling 7–8× on 16 threads (7.95× search, 7.79× build). The comparison predictions were
  partly wrong (FAISS fastest, the gap smaller than expected) and are recorded as wrong.
- **The fair-comparison rules held up** at the gate: recall reproduced to 0.0016 from a clone.

### What was hard

- **A real compiler bug:** MinGW's `thread_local` destructors corrupted the heap (16 of 20 runs). Proving it took a
  minimal repro with controls, and the controls found a bug in my repro first. `VisitedPool` replaced it.
- **A tolerance chosen without data:** ±0.02 recall failed CI with no race; the measured seed spread was ~0.1.
- **Long runs on a laptop:** a run lost to sleep (5-minute timer) and one lost to an in-memory `/tmp`.

### What changes for B7

- Know where every long run writes, and keep the copy in the same script.
- Measure the noise (seeds, runs) before choosing a test threshold.
- The remaining gap to hnswlib / FAISS is per-query memory cost: prefetching and node layout are the first
  experiments, measured with the same harness.

### Numbers to quote (checked at this gate)

| Number | What |
|---|---|
| 7.95× / 7.79× | search / build speed-up on 16 threads (8 cores), SIFT-1M |
| 83–85 s | SIFT-1M build on 16 threads (650 s on one) |
| 22,900 QPS | SIFT-1M at ef 80 (recall 0.974) on 16 threads |
| 1.3–1.45× / 1.45–1.5× | hnswlib / FAISS faster at equal recall, one thread; 1.15× / 1.4× on 16 |
| 1.2–1.4× | hnswlib's lead on SIFT-small now (was ~3× before AVX2) |
| 0 / 150 | TSan reports / tests, under both clang (CI) and GCC |
| 150 C++ + 94 Python tests; 6 CI jobs | at `fb8a52c` |
