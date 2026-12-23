# Gate B7 and retrospective notes (profiling and one optimisation from it)

Date: 18 Apr 2027 in the plan; done 23 Dec 2026. Commit checked: `2311411`, from fresh clones of the public
repository: Windows (C++, SIFT-small downloaded by the script) and WSL2 (set up by `scripts/setup_wsl.sh` alone; the
SIFT-1M vector files copied from the existing WSL copy, SHA-256 prefix 21f66e2975057b57 as at gate B6, where the
download script itself was checked).

## Gate B7: every item with its evidence

| # | Item (PLAN.md) | Evidence | Result |
|---|---|---|---|
| 1 | Profiling story: perf in WSL2, flamegraph, cache misses on neighbour lists | ADR 0027, `bench/profile_search.sh`, results with flamegraphs (`docs/results/profile-sift1m-20261223`, `-prefetch8`). **From the clone**, the script ran end to end (its own index, its own FlameGraph clone, no root): **497,798 instructions per query** against the committed 497,730 (+0.01%); IPC 0.76 (committed 0.75); 3,224 lines waited for from RAM (3,184); 6,829 software-prefetch lines (6,800); self time distance 33%, visited table 15%, prefetch instructions 14% (committed 33% / 19% / 12%) | ✅ |
| 2 | One optimisation from it, numbers before and after | ADR 0028: software prefetching, results bit-identical (tests and 6 planted bugs). **From the clone** (`scripts/prefetch_ab.py --lines 0,8 --runs 2`; "off" is now the original one-pass loop): SIFT-1M **1.35× / 1.38× / 1.41×** at ef 40 / 80 / 200 (committed against the old code: 1.31–1.42×); SIFT-small 1.02–1.05× (1.00–1.01×). Counters before and after in ADR 0028 | ✅ |
| 3 | "Why we are X% below hnswlib" in the README | README section and ADR 0029, from `bench/profile_libraries.py`. **From the clone**: instructions per query vsearch **502,242** / hnswlib **351,355** / FAISS **292,807** (committed 502,196 / 351,489 / 292,807); RAM waits 3,138 / 8,199 / 8,690 (3,197 / 8,292 / 8,703); IPC 0.76 / 0.52 / 0.43. The comparison charts with prefetching regenerate byte-identical | ✅ |
| 4 | Tests and CI | Windows clone: 0 warnings, 155 / 155 without and with data; the bench's `--prefetch 0` and `8` give identical recall and distance counts. WSL clone: 0 warnings, 155 C++ and **100 Python**; **GCC ThreadSanitizer 155 / 155, 0 reports** (the search loop changed). All five comparison plots byte-identical. CI green on `4f7fa33` (six jobs); `2311411` only re-wraps a docstring | ✅ |

**Gate B7 passed**, 116 days ahead of the planned 18 Apr.

**What reproduced how closely:** instruction counts to 0.01–0.04% (the only differences come from the clone building its
own index on 16 threads, which is not deterministic); RAM waits and IPC to ~1–3%; the time shares to a few points
(the visited table 15% against 19%); the A/B speed-up to within its committed range.

## Retrospective notes (B7 sessions 1–3)

### What went well

- **Instruction-level reading:** the function profile said "make distance faster"; the annotated loop said "it's
  waiting for memory" (72% of the samples on the instruction after a load). That decided the optimisation.
- **Counting by subtraction, then with perf's control FIFO:** per-query counters without loading in them, for our
  own bench and inside other libraries' Python processes.
- **A runtime knob in one binary** for the A/B, and an "old" binary for the cost of the change itself: that is how
  the 21–31% slowdown of my first version was found.
- **Measuring the competitors with the same counters** replaced a plausible story (memory layout) with the actual one
  (instruction count), and showed vsearch ahead of hnswlib on 16 threads.

### What was hard

- **Contaminated runs:** Task Manager open gave +51% cycles with identical instructions; profiles now need a quiet
  machine, and the two counter groups' cycles must agree.
- **Broken call stacks** with prefetching (a quarter of the samples), which made "inside search" misleading; the
  summary over all samples fixed it.
- **Predictions:** right on direction for memory, wrong on details three times (one line vs eight, hnswlib's RAM
  waits, FAISS's instruction count). Each is recorded with the result.
- **A slip of mine:** ADR 0027 first said the visited table was 1 byte per node; it is 4. Corrected and noted.

### What changes next (B8, 6 Jun: round-2 feature and tombstone deletes)

- Re-profile after each feature with `bench/profile_search.sh`: instruction counts are the regression check that
  doesn't drift.
- The instruction levers in ADR 0029 (kernel dispatch once per search, inlining the comparator and the list lookup,
  16-bit visited marks) are measured candidates, to try if time allows; B8's features come first.

### Numbers to quote (checked at this gate)

| Number | What |
|---|---|
| IPC 0.46 → 0.75 | SIFT-1M search before / after prefetching |
| 9,709 → 3,184 | cache lines per query waited for from RAM |
| 1.31–1.42× | SIFT-1M speed-up from prefetching (whole vectors), identical answers |
| 1.02–1.07× / 1.00–1.08× | hnswlib's / FAISS's lead on one thread at equal recall (was 1.30–1.45× / 1.43–1.51×) |
| 2–4% ahead | of hnswlib on 16 threads (FAISS 18–23% ahead) |
| 502k / 351k / 293k | instructions per query, vsearch / hnswlib / FAISS |
| 155 C++ + 100 Python tests; 6 CI jobs | at `2311411` |
