# Every README number, re-run from a fresh clone (B-final, 28 Dec 2026)

`bash scripts/reproduce_all.sh results/reproduce-20261228` in a fresh WSL2 clone of commit `85371d2` (one later commit,
`9a1331b`, changed only `scripts/kernel_ab.py` and was pulled before the kernels step). It ran unattended from 00:48
to 05:54 IST. **The WSL2 clock is UTC**, so the files say 27 Dec 19:18 to 28 Dec 00:23. Each step's folder holds
`log.txt` (what it printed), its raw outputs, and `.done` (its duration). `load.log` is the CPU load before each
timed step. The clone's path is written as `.` throughout (the script's last step checks it). The comparison with
committed values and the verdicts: [docs/retrospective-b-final.md](../../retrospective-b-final.md);
the method: [ADR 0035](../../decisions/0035-one-script-reproduces-everything.md).

| Folder | What it reproduces (README section) |
|---|---|
| `environment/` | commit, CPU, compilers, package versions |
| `data/` | SHA-256 of every data file against the recorded values |
| `tests/` | ctest with each kernel (179 / 179), pytest (120), the demo |
| `sanitizers/` | ThreadSanitizer, `-march=x86-64-v3` with each kernel, Python under ASan + UBSan |
| `old-benches/` | the benches built at `3addb9f` (before the AVX2 kernels) and `056bcfa` (before prefetching) |
| `indexes/` | the saved SIFT-1M indexes (one build thread; 16) and the clustered 100k index |
| `compare-1thread/`, `compare-16threads/` | vs hnswlib and FAISS (`summary.csv`, `equal-recall.txt`, `recall-qps.png`) |
| `prefetch-ab/` | prefetching: 0, 1 and 8 lines per vector against the old one-pass loop |
| `profile/`, `profile-libraries/` | perf counters per query, call stacks, flamegraph; the same counters for all three libraries |
| `kernels/` | old loop, 32-lane scalar, AVX2 (prefetching off in every variant) |
| `quantization-study/`, `quantization-graph/`, `quantization-1thread/`, `quantization-16threads/` | int8: by brute force; in the graph; where it pays, on 1 and 16 threads |
| `deletes/` | tombstones, 10% and 30% deleted |
| `threads/` | search on 1–16 threads, and latency |
| `sift1m-detail/` | SIFT-1M on one thread: 3 builds, QPS, memory, brute force |
| `build-threads/` | parallel build on 1, 4, 8 and 16 threads |
| `privacy/` | the check that no home directory path was written |
