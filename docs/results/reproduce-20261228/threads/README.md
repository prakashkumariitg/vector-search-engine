# Search throughput by thread count (27 Dec 2026)

`sift`, saved index `sift-m16-efc200.vsidx`; 3 runs per thread count, interleaved, not pinned; 5 timed batches per efSearch, median batch.
Environment: GCC 15.2.0; NDEBUG, optimised; 64-bit; 16 logical CPUs usable by this process; distance kernel avx2 (best here: avx2)
CPU load before runs: 6–21%

Recall and distances per query: identical for every thread count and run (checked).

## efSearch 40 (recall@10 0.9271, 861.6 distances/query)

| threads | QPS, median (min–max) | speed-up vs 1 thread | per thread |
|---:|---:|---:|---:|
| 1 | 6,315 (6,135–6,329; range 3%) | 1.00× | 100% |
| 2 | 10,958 (10,767–11,649; range 8%) | 1.74× | 87% |
| 4 | 20,863 (20,734–20,989; range 1%) | 3.30× | 83% |
| 8 | 31,253 (31,163–31,263; range 0%) | 4.95× | 62% |
| 16 | 42,502 (42,346–42,519; range 0%) | 6.73× | 42% |

Latency, one thread, each query timed alone (median of runs): p50 155.7 us, p99 253.4 us.

## efSearch 80 (recall@10 0.9744, 1,457.1 distances/query)

| threads | QPS, median (min–max) | speed-up vs 1 thread | per thread |
|---:|---:|---:|---:|
| 1 | 3,599 (3,552–3,629; range 2%) | 1.00× | 100% |
| 2 | 6,389 (6,228–6,442; range 3%) | 1.78× | 89% |
| 4 | 11,813 (11,778–12,020; range 2%) | 3.28× | 82% |
| 8 | 17,774 (17,687–17,830; range 1%) | 4.94× | 62% |
| 16 | 24,002 (23,929–24,064; range 1%) | 6.67× | 42% |

Latency, one thread, each query timed alone (median of runs): p50 276.0 us, p99 423.9 us.

## efSearch 200 (recall@10 0.9956, 3,045.9 distances/query)

| threads | QPS, median (min–max) | speed-up vs 1 thread | per thread |
|---:|---:|---:|---:|
| 1 | 1,659 (1,656–1,661; range 0%) | 1.00× | 100% |
| 2 | 2,902 (2,875–2,939; range 2%) | 1.75× | 87% |
| 4 | 5,434 (5,406–5,442; range 1%) | 3.28× | 82% |
| 8 | 7,971 (7,967–7,989; range 0%) | 4.80× | 60% |
| 16 | 10,817 (10,809–10,833; range 0%) | 6.52× | 41% |

Latency, one thread, each query timed alone (median of runs): p50 612.1 us, p99 884.1 us.
