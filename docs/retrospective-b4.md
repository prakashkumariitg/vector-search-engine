# Gate B4 and the January retrospective

Date: 31 Jan 2027 in the plan; done 20 Dec 2026. Commit checked: `49409fa`, from fresh clones of the public
repository: one on Windows (C++), one in WSL2 (Python), each into an empty folder, following only the README and
the scripts.

## Gate B4: every item with its evidence

| # | Item (from PLAN.md, written in early December) | Evidence | Result |
|---|---|---|---|
| 1 | pybind11 module with zero-copy numpy | WSL clone set up by `scripts/setup_wsl.sh` alone: 0 warnings, module built (`.cpython-314-x86_64-linux-gnu.so`). Zero-copy is tested by address, not assumed: a float32 C-contiguous array reaches C++ at the same address, other inputs are converted once, results are numpy-owned arrays filled in place; add and search release the GIL (a main-thread pause test). 18 such tests pass in the clone, and pass again under ASan + UBSan | ✅ |
| 2 | Python harness | `bench/compare.py` from the clone: same data, settings and timing method for both libraries, results with the environment recorded. A 1-run smoke run reproduced the committed official run's **recall in 18 of 18 (library, efSearch) rows**, exactly. Its QPS is not evidence (one short run in a VM, ADR 0020) | ✅ |
| 3 | First recall-vs-QPS plot on SIFT-small against hnswlib, matched M / efConstruction / efSearch | `docs/compare-siftsmall.png` (M 16, efC 200, efSearch 10–160, one thread each, 5 rotated runs). From the clone, `bench/plot.py` on the committed data regenerates a **byte-identical** PNG. Reading: hnswlib ≈ 3× our QPS at equal recall, AVX ≈ 1.25× of it, 2.3–2.5× still unexplained (README, ADR 0020) | ✅ (after a fix, below) |
| 4 | Recall regression test in CI (fixed-seed data, recall floor) | `tests/test_recall_floor.cpp` runs in all three compiler jobs: data generated in integers, checksum-tested bit-identical; floors at ef 10 / 24 / 40 with margins from a seed sweep; 5 of 6 planted regressions caught. In the Windows clone (MinGW GCC 14.2, a fourth toolchain): recall 0.8505 / 0.956 / 0.982, checksums equal | ✅ |
| 5 | All tests and CI green | Windows clone: 0 warnings; **131 pass** without data (3 skipped, as CI), **131 / 131** with SIFT-small (SHA-256 verified). WSL clone: 0 warnings, **131 / 131** C++, **80 / 80** Python; the ASan + UBSan run passes. CI on `49409fa`: five jobs green (GCC, Clang ASan + UBSan, MSVC, Python, clang-format) | ✅ |

**Gate B4 passed**, 42 days ahead of the planned 31 Jan, but not on the first run. The first fresh-clone run (of
`29408be`) found two things the working copy had hidden:

1. **The official results were never committed.** The `.gitignore` line `results/` (meant for raw output in
   `bench/results/`) also matched `docs/results/`, so the data behind the README's comparison table, cited by ADR
   0020, existed only on one disk. The plot step failed in the clone. Fixed: the patterns are now `/results/` and
   `bench/results/`, and the 20 result files are committed. The first committed copy also carried an absolute home
   path; `compare.py` now records paths relative to the repository (tested).
2. **The ASan run failed in hnswlib.** hnswlib 0.8.0 allocates `knnQuery`'s result arrays with `new[]` and its
   pybind11 capsule frees them with `delete` (`python_bindings/bindings.cpp:636`): an allocation mismatch in the
   other library. The end-to-end comparison test, added in session 5, runs an hnswlib worker, and the ASan script
   hadn't been re-run since. Fixed narrowly: that one test runs with only `alloc_dealloc_mismatch` off; every other
   test keeps every check.

The second run (of `49409fa`) passed every item on both clones.

## Retrospective

### What went well

- **Measuring the claim, not the intent.** Zero-copy is checked by comparing addresses; the GIL release by how
  long the main thread stalls; save / load parity by byte-identical files from Python and C++. Each would have
  "worked" by inspection, and two didn't at first (below).
- **A fair comparison before a flattering one.** Reading hnswlib's `setup.py` showed `-march=native`; the
  comparison then got an AVX-free hnswlib build (verified by counting ymm instructions: 446 → 0) so that the gap
  could be split into a measured part (AVX ≈ 1.25×) and an honestly unexplained part (2.3–2.5×).
- **Planted bugs kept paying.** 53 planted in sessions 2–7, all caught by the suite; the survivors along the way
  each led somewhere: dead code in save (session 4), a missing thread-count record (session 5), a flat recall
  margin too loose at high efSearch (session 7).
- **Checks that look paranoid caught real faults.** The data checksum caught FMA contraction on GitHub's GCC on its
  first CI run; the fresh-clone gate caught uncommitted results and a stale ASan run.

### What was hard

- **Tests that passed for the wrong reason, twice.** The GIL test started its clock after the worker had already
  done its work; pytest swallowed the ASan report, so a crash looked like a pass. Both were found only by planting a
  bug and seeing the test stay green.
- **Concurrency.** Readers holding a `shared_mutex` starved a writer (an add took 189 s instead of 1.4 s) until a
  turnstile was added; the session 2 bindings kept a view of a temporary array (a use-after-free that only ASan
  showed).
- **Timing inside a VM.** Single runs in WSL2 vary 10–30% whether pinned or not, so December's method (pin each run
  to one CPU) didn't carry over; medians of 5 rotated runs repeat within about 5%.
- **"The same compiler" isn't one configuration.** Same GCC version, different default target: FMA on GitHub,
  not in WSL.

### What I'd do differently

- **Re-run every check script after adding tests**, not only the test command. The ASan script went stale for three
  sessions.
- **Run a fresh-clone check whenever data is committed or cited**, not just at the gate: an ignore rule silently
  dropped the results for a day.
- **Generate test data in integers from the start** when it must be identical across toolchains.

### What changes for the next phase (gate B5, 20 Feb: SIFT-1M and AVX2 distances)

- SIFT-1M (512 MB of vectors, far beyond cache) must load and build, with recall, QPS, build time and memory per
  vector recorded. The 2.3–2.5× remainder against hnswlib is the open question; AVX2 distances test its first
  candidate. Re-run the full comparison
  (5 rotated runs, same session) before and after, and quote ratios, not absolute QPS.
- AVX2 makes float results depend on instruction choice (as FMA did): the plan requires it tested equal to the
  scalar path, so the tests must say equal how (a stated tolerance, or the same summation order), and the recall
  floor must hold on every compiler, including the scalar fallback CI runs.
- Keep: planted bugs per feature, brute force as the referee, the invariant checker, a fresh clone at each gate.
- Open items carried over: prefetching and node layout (other gap candidates), greedy descent untested at scale,
  ThreadSanitizer (B6), dedupe on insert, format v2, the ~20% whole-process effect on the 200k set, hnswlib's
  allocation mismatch (worth reporting upstream after checking its latest source).

### Numbers to quote (all re-checked at this gate)

| Number | What |
|---|---|
| ≈ 3× (2.9–3.3×) | hnswlib QPS ÷ ours at equal recall, SIFT-small, WSL2, medians of 5 |
| ≈ 1.25× / 2.3–2.5× | the part of the gap from AVX / the part still unexplained |
| 0.980 / 0.981 at efSearch 20 | recall@10 ours / hnswlib: the same algorithm |
| 189 s → 1.4 s | an add under concurrent searches, before / after the writer turnstile |
| 0.8505 / 0.956 / 0.982 | recall floor test at efSearch 10 / 24 / 40, identical on 4 toolchains |
| 131 C++ + 80 Python tests; 5 CI jobs | at `49409fa` |
