# The 2-minute demo: script

What the video shows, in order: what it is, that it works (live), and why its numbers can be trusted. The live part
is `python examples/demo.py` on SIFT-small: about 4 seconds, and every line it prints is a claim it checks (it exits
1 if one fails; CI runs it on generated data). SIFT-1M appears only through committed plots: building it live takes
minutes.

## Before recording

- In WSL: `bash scripts/setup_wsl.sh` (builds the module and runs every test), `bash scripts/download_siftsmall.sh`,
  then run `python examples/demo.py` once so the files are cached.
- Terminal font 16 pt or larger, a dark theme, about 110 columns wide; notifications off; 1080p.
- Open in browser tabs, in order: the README (top), the README's architecture diagram, the plot
  `docs/compare-sift1m-1thread-prefetch.png`, the "Why vsearch is (and isn't) behind" table, the CI page (a green
  run), and `docs/retrospective-b8.md`.
- Recording on Windows: Xbox Game Bar (Win + Alt + R) records one window; Clipchamp (built in) cuts and joins.
- Read the script aloud once with a timer: 2:00 is the limit, not the goal.

## Script

| Time | On screen | Say (about 140 words a minute) |
|---|---|---|
| 0:00–0:12 | README, top: the "At a glance" table | "This is vsearch: approximate nearest-neighbour search, written from scratch in C++20 around the HNSW graph. On a million SIFT vectors it's level with hnswlib on one thread, within 7 percent either way, and ahead of it on sixteen." |
| 0:12–0:30 | README: the architecture diagram | "Python bindings over a C++ index. The thick path is where search time goes: a beam search over the graph, prefetching vectors before it needs them, and AVX2 distance kernels with a scalar fallback that gives bit-identical answers." |
| 0:30–0:40 | Terminal: type `python examples/demo.py`, press Enter | "Here it is live, on ten thousand SIFT vectors. Every line this prints, the program checks." |
| 0:40–0:55 | Steps 1 and 2 of the output | "The build on one thread, then on all sixteen. Recall against exact search rises with efSearch: 0.98 at twenty, 0.996 at forty, in tens of microseconds. All threads give the same answers." |
| 0:55–1:05 | Step 3 | "int8 codes: four times smaller. Alone they lose about one percent recall; re-ranking twenty candidates with the floats gets it all back." |
| 1:05–1:20 | Steps 4 and 5 | "Deletes: I remove every query's true nearest neighbour and ten percent more. Zero deleted ids come back. Saving is refused while deletions exist, a saved index gives identical answers, and one flipped byte is rejected." |
| 1:20–1:35 | The SIFT-1M plot with prefetching | "Against hnswlib and FAISS: same data, same parameters, same threads, compared at equal recall. Profiling with perf showed search waiting on memory, so it now prefetches: 1.3 to 1.4 times faster." |
| 1:35–1:47 | The "Why vsearch is (and isn't) behind" table | "What's left: we execute more instructions per query, but wait on memory 2.6 to 2.8 times less. On sixteen threads that makes us 2 to 4 percent faster than hnswlib." |
| 1:47–2:00 | CI page, then a retrospective | "179 C++ and 120 Python tests, sanitizers on three compilers, planted bugs for every feature, and every gate re-run from a fresh clone. The limits are in the README." |

## After recording

- Watch it once at normal speed: every number said must match the README.
- Upload it (YouTube, unlisted) and put the link at the top of the README.
- If B-final session 1's clean-clone run changes a number, re-check this script before recording.
