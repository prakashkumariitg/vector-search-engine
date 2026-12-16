# Gate B-MVP and retrospective (Day 18)

Date: 31 Dec 2026 in the plan; done 16 Dec 2026. Commit checked: `0497e87`, from a fresh clone of the public
repository into an empty folder.

## Gate B-MVP: every item with its evidence

| # | Item (from PLAN.md, written in early December) | Evidence | Result |
|---|---|---|---|
| 1 | Visited-list reuse, with QPS before and after | The Day 10 commit (`8cc2bb2`) against its parent (`1b3ddc9`), re-measured today: 5 alternating pairs, each run pinned to one CPU, quiet machine (11–21% load). Identical recall and distances per query (222.2 at ef 10, 461.4 at ef 40), so only the visited table differs. Faster in **10 of 10** pairs: median **9,854 → 19,196 QPS at ef 10 (1.95×)**, **4,204 → 7,944 at ef 40 (1.89×)** | ✅ |
| 2 | Contiguous layer-0 storage, with QPS before and after | The Day 15 commit (`2f790ff`) against its parent (`a209e6e`) on the 200k set (beyond L3), re-measured today, pinned, alternating, 3 pairs. With Day 15's 5 passes of ~10 ms the result was noise (the layout even looked slower). With **101 passes (~1 s per row): faster in 9 of 9 row-pairs, median ≈ +7–8%** at ef 10 / 40 / 100 (range +1% to +14%); builds 5–21% faster. Identical recall and distances. **Day 15's ≈ +20% was overstated** and is corrected in ADR 0015, `docs/results.md` and the journal | ✅ |
| 3 | Save / load round trip gives identical results; corrupt files rejected | In the clone: 19 save / load tests pass. Real SIFT-small round trip with the clone's build: recall and distances identical at ef 10, 20, 40, 100; all 8 rules hold after load (0.044 s vs a 3 s build). A truncated copy fails ("header says 10000 vectors … more than the 3000000-byte file can hold"); a copy with one flipped byte fails ("checksum mismatch") | ✅ |
| 4 | README v0 with a results table, hardware stated | README at `0497e87`: headline table (recall next to every speed, speed-up at that recall), CPU, RAM, OS, compiler and flags, method, ranges | ✅ |
| 5 | All tests and CI green | Fresh clone, Release, warnings as errors: **0 warnings**. `ctest` without data (as CI): 124 pass, 3 skipped. SIFT-small downloaded, SHA-256 verified: **127 / 127 pass**, none skipped. CI on `0497e87`: GCC Release, Clang Debug ASan + UBSan, MSVC Release all green | ✅ |

**Gate B-MVP passed**, 15 days ahead of the planned 31 Dec. Both speed items were re-measured today rather than
accepted as written. Item 1 held (1.8× under load on Day 10; 1.9–2.0× now, pinned and quiet). Item 2 held in
direction but not in size: ≈ +20% on Day 15 became ≈ +7–8%. The gate asks for QPS before and after, not a target,
so it passes; the corrected number is what gets quoted.

## Retrospective

### What went well

- **Brute force as the referee, from Day 1.** Every graph result had an exact answer to compare with. It caught a
  test passing by luck (Day 12: the ef ≥ n exactness test passed for inner product only because 2 of 400 nodes
  happened to be reachable) and explained the 0.939 recall ceiling down to the exact 61 missed neighbours.
- **Planted bugs for every feature.** **10 survived at first**, or were caught only by luck or by a test CI
  doesn't run, and each became a new test: a tie bug hidden by ids inserted in order (now shuffled), the text-mode
  bytes bug (caught only by the SIFT test, skipped in CI), the level generator's extremes (caught by accident),
  beam not widened to k (no ef < k test), the epoch wrap-around stale mark, "accept every neighbour" (found only
  by counting heap pushes), an exact-tie case in selection, rules 6 and 7 of the checker (needed test hooks), the
  float-length overflow (3e30² in float), and rule 3 without its sort. A suite that never fails a planted bug is
  unproven.
- **Measuring before believing.** The 0.939 ceiling, the island on layer 1, inner product's orphans and the
  duplicate islands were each found by counting (unreachable nodes, incoming links), not by reasoning.
- **Exact work counters.** Distances per query never vary between runs, machines or load. They separated "same
  work, different time" (layout, visited table) from "different work" (selection rules) every time.
- **One invariant checker, used everywhere:** tests, the bench (refuses to report on a broken graph), every load.

### What was hard

- **Measurement, not algorithms.** Four of my timing conclusions were wrong, the last found only at this gate: Day 15 twice (other sessions'
  jobs, up to 12 cores: "+15–28% in cache", then "no gain beyond cache"), and Day 17's guess of heat (tested: a run
  after a 2.5-minute build was no slower). The real cause of quiet-machine noise was the thread moving between
  cores: pinning cut the range from 21% to 2%. And at the gate: Day 15's +20% layout gain was really ≈ +7–8%;
  its timed passes lasted ~10 ms, too short to time (pinned with 5 such passes, the sign even flipped).
- **A shared machine.** Other sessions (project A's load tests, Docker in WSL) ran during several measurements.
  Their CPU use partly hides inside the WSL VM, so per-process lists understate it; total CPU is the honest check.
- **Wrong first explanations of graph behaviour.** The duplicate islands looked like id ties until incoming-link
  counts disproved it (Day 13); the layer-1 island was only partly the selection rule.
- **Tooling friction on Windows:** a mismatched libstdc++ DLL (0xc0000139), cp1252 default encodings, CRLF journal
  files, and a test harness built from nested heredocs that hung. Each cost time once and is now a rule.

### What I'd do differently

- **Time intervals of a second, not milliseconds.** Count how long one timed pass lasts before trusting it.
- **Pin and alternate from Day 1.** Every benchmark through one runner (`run_results.py` now), CPU pinned, A/B
  binaries alternating, load sampled. Day 10's 1.8× was right, but only luck made it so.
- **Build the beyond-cache dataset on Day 3, not Day 15.** SIFT-small fits in L3, so it can't show memory effects;
  every speed claim before Day 15 was an in-cache claim without saying so.
- **Write the results method before the first number,** not on Day 17, so the README never collects numbers taken
  under different conditions.
- **Check the machine before benchmarking, as PLAN.md rule 5 already says** ("stop Docker while benchmarking"). I
  didn't check until the numbers went wrong.

### What changes for the next phase (January: gate B4)

- Every timing goes through `scripts/run_results.py` (pinned, interleaved, 3 runs, load sampled); totals of CPU,
  not process lists, decide "quiet".
- The hnswlib comparison (B4) gets matched M / efConstruction / efSearch, the same thread count, and the same
  pinning; distance counts can't be compared (hnswlib doesn't expose them), so recall-vs-QPS curves carry it.
- Each new feature keeps the three habits that worked: a hand-worked example reproduced in a test, a brute-force
  comparison, planted bugs.
- Open items carried over: prefetching neighbour vectors, dedupe on insert, memory-mapped loading and a faster
  checksum (format v2), the one 200k run that was ~20% faster at everything.
