# Search throughput by thread count (20 Dec 2026)

`sift`, saved index `sift-m16-efc200.vsidx`; 3 runs per thread count, interleaved, not pinned; 5 timed batches per efSearch, median batch.
Environment: GCC 14.2.0; NDEBUG, optimised; 64-bit; 16 logical CPUs usable by this process; distance kernel avx2 (best here: avx2)
CPU load before runs: 1–39%

Recall and distances per query: identical for every thread count and run (checked).

## efSearch 40 (recall@10 0.9271, 861.6 distances/query)

| threads | QPS, median (min–max) | speed-up vs 1 thread | per thread |
|---:|---:|---:|---:|
| 1 | 5,243 (5,102–5,632; range 10%) | 1.00× | 100% |
| 2 | 9,753 (9,110–11,624; range 26%) | 1.86× | 93% |
| 4 | 16,764 (16,494–16,768; range 2%) | 3.20× | 80% |
| 8 | 27,569 (27,540–27,813; range 1%) | 5.26× | 66% |
| 16 | 40,425 (40,407–40,842; range 1%) | 7.71× | 48% |

Latency, one thread, each query timed alone (median of runs): p50 182.3 us, p99 365.6 us.

## efSearch 80 (recall@10 0.9744, 1,457.1 distances/query)

| threads | QPS, median (min–max) | speed-up vs 1 thread | per thread |
|---:|---:|---:|---:|
| 1 | 2,882 (2,865–3,312; range 16%) | 1.00× | 100% |
| 2 | 6,163 (5,748–6,302; range 9%) | 2.14× | 107% |
| 4 | 9,319 (9,280–9,733; range 5%) | 3.23× | 81% |
| 8 | 15,656 (15,576–15,854; range 2%) | 5.43× | 68% |
| 16 | 22,902 (22,442–23,145; range 3%) | 7.95× | 50% |

Latency, one thread, each query timed alone (median of runs): p50 340.7 us, p99 652.8 us.

## efSearch 200 (recall@10 0.9956, 3,045.9 distances/query)

| threads | QPS, median (min–max) | speed-up vs 1 thread | per thread |
|---:|---:|---:|---:|
| 1 | 1,296 (1,254–1,420; range 13%) | 1.00× | 100% |
| 2 | 2,773 (2,614–2,877; range 9%) | 2.14× | 107% |
| 4 | 4,220 (4,196–4,245; range 1%) | 3.26× | 81% |
| 8 | 7,068 (7,038–7,196; range 2%) | 5.45× | 68% |
| 16 | 10,371 (10,151–10,445; range 3%) | 8.00× | 50% |

Latency, one thread, each query timed alone (median of runs): p50 731.5 us, p99 1324.3 us.
