# 34. The docs checked like code; the README current first

Date: B-final session 2 (27 Dec 2026) · Status: accepted

## Context

B-final asks for the README, the architecture diagram and the ADRs to be final. The README had grown one session at
a time, so it was chronological: its first table (16 Dec) predated the AVX2 kernels and was 2.5× slower than the
current code, and the current comparison with hnswlib and FAISS sat 250 lines down. Later work had made some of its
sentences false ("no deletes"; "hnswlib prefetches, we don't"; int8 "in progress"), and four ADRs (0001, 0003, 0006,
0007) were missing from its list of decisions. Twelve ADRs described decisions that later ADRs had changed, with no
pointer forward. Nothing would have caught any of this: links and paths rot silently with each rename.

## Decision

- **`scripts/check_docs.py`, run in CI on every push** (the formatting job): every relative link or image in the
  Markdown resolves, **to a file git would commit** (tracked, or untracked but not ignored: a git-ignored file
  exists only on the machine that made it); every repository path written in code (`bench/delete_study.py`, or a command in a code block)
  exists, except git-ignored local output (`data/`, `build*/`, `bench/results/`) and placeholders (`<run>`, `*`,
  `{a,b}`); the ADRs are numbered 0001… with no gap or repeat, each titled with its own number and with a Status
  line; every ADR number appears in the README. Output is `FILE:LINE: message`, exit 1 on any problem.
- **The README is current first:** what it is, the headline numbers, the architecture diagram, how a search works,
  usage, then the results by feature (each section says when it was measured), how it's checked, the limits, how
  to build and reproduce. Replaced measurements move, with their dates, to `docs/history.md`: they are the evidence
  for "how the gap closed", so they are kept, not deleted.
- **The architecture diagram is Mermaid** in the README: text that GitHub renders, reviewed in diffs like code. It
  shows parts and dependencies, the search path marked (the hot path, ADR 0027), and the boundaries: Python and C++;
  AVX2 and scalar.
- **ADRs aren't rewritten when a decision changes:** the amended record gets a "Later changes" line under its
  status, linking the ADR that changed it; the reasoning at the time stays readable. Added to 12 ADRs (0005, 0006,
  0008, 0009, 0010, 0012, 0014, 0016, 0019, 0020, 0023, 0026).

## Tests and planted bugs

`python/tests/test_check_docs.py`: 10 tests on a small generated repository (a correct one passes; a broken link and
a missing path are reported with their line, in prose, code spans and code blocks; a link whose text wraps is
checked; links resolve from their own folder; an ADR gap, a wrong title number and an ADR missing from the README are reported; in a git repository a git-ignored file counts as missing) and one
that the real repository passes. Eleven planted bugs in the checker, all caught: code fences not skipped, `#fragment` kept, links
resolved from the root, placeholders not skipped, gaps not checked, title numbers not compared, code blocks
ignored, line numbers from 0, the README list not checked, a wrapped link's text, git-ignored files counted as
present.

## Predictions (written in the lesson) vs results

- Broken links or paths on the first run: 2–6 → **1 real one, found only by CI**: the parallel-build results
  (`docs/results/build-threads-20261220`), linked from the README and ADR 0025 since 20 Dec, **had never been
  committed**: `.gitignore`'s `build-*/` (meant for `build-tsan/` and the like) matched that folder too. It existed
  on this laptop, so the local run passed. Fixed: the pattern is anchored (`/build-*/`), the results are committed,
  and the checker now asks git what a clone would contain. Locally, the first run's reports were 0 real ones; the first run's 6 reports were the checker's own
  mistakes (placeholders such as `compare_sift1m*.json`, and git-ignored output), fixed before the tests were
  written. What it did find: 4 ADRs missing from the README. And a gap in the checker itself, found while reading its
  output: a link whose text wrapped onto a second line wasn't checked (the pattern needed the `[` on the same line).
  It now matches the `](target)` alone, with a test.
- Stale README statements: 6–10 → **9**: "no deletes" in the limits; "hnswlib prefetches, we do neither" in the
  comparison; int8 "in progress"; a caveat about tables "above the Distance kernels section" that had moved; "a
  fifth CI job" with six; a structure table describing `docs/results/` as two runs, `bench/` as the comparison only
  and `scripts/` as downloads and one runner; two limits run into one bullet; a stray sentence in the status block;
  the SIFT-1M and concurrent-search sections showing QPS from before prefetching without saying so. **A tenth was
  found in B-final session 3**, checking every claim against the code for the CV bullets: Known limits said the
  Python module "has no `add_many` yet", but `Index.add(..., num_threads=N)` has called it since February session 5.
- ADRs needing a "Later changes" line: 5–8 → **12**. Every feature after the minimum version touched the search
  path or the file format, and each of those has an older ADR.

## Consequences

- **A file that doesn't exist yet is written as plain text, not as code** (NEXT.md plans files): the first full run
  flagged three planned files in NEXT.md, which this session had just written.

- A rename that breaks a link or a path fails CI on that push. A number in prose is not checked: B-final session 1
  re-runs every number from a clean clone instead.
- The README's first screen is the current state; the history is one link away.
