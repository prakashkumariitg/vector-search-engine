# Distance kernels: old loop, 32-lane scalar, AVX2 (20 Dec 2026)

`python scripts/kernel_ab.py --old-bench <bench built at 3addb9f> --runs 3`, commit 38df53f. Windows 11, AMD Ryzen 7
7435HS, GCC 14.2 (MinGW-w64) -O3, one thread pinned to CPU 2, 3 runs per variant in separate processes,
interleaved with the order rotating; CPU load at run starts 0–18%. Medians over the 3 runs (min–max). Recall and
distances per query were identical in every variant and run (SIFT distances are whole numbers, exact in every
kernel). Raw outputs: the `.txt` files here (`<configuration>-<variant>-<run>.txt`).

| configuration | row | recall@10 | dist/query | old | scalar | avx2 | scalar ÷ old | avx2 ÷ scalar | avx2 ÷ old |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SIFT-small brute force | exact | 1.0000 | – | 849 (844–857) | 2,171 (2,128–2,185) | 4,741 (4,739–4,762) | 2.56× | 2.18× | 5.58× |
| SIFT-small HNSW | ef 20 | 0.9800 | 301.6 | 18,190 (18,145–18,281) | 32,557 (32,356–32,636) | 46,414 (46,115–47,522) | 1.79× | 1.43× | 2.55× |
| SIFT-small HNSW | ef 40 | 0.9960 | 482.2 | 10,887 (10,869–10,971) | 19,153 (18,932–19,165) | 26,998 (26,967–27,485) | 1.76× | 1.41× | 2.48× |
| SIFT-small HNSW | build (s) | | | 3.02 | 1.78 | 1.32 | | | 2.3× |
| SIFT-1M HNSW (loaded index) | ef 40 | 0.9271 | 861.6 | 3,366 (3,345–3,458) | 4,044 (4,020–4,049) | 6,343 (6,291–6,530) | 1.20× | 1.57× | 1.88× |
| SIFT-1M HNSW (loaded index) | ef 80 | 0.9744 | 1457.1 | 1,937 (1,920–1,970) | 2,321 (2,263–2,332) | 3,532 (3,531–3,650) | 1.20× | 1.52× | 1.82× |
| SIFT-1M HNSW (loaded index) | ef 120 | 0.9880 | 2014.1 | 1,381 (1,380–1,385) | 1,651 (1,613–1,670) | 2,496 (2,485–2,574) | 1.20× | 1.51× | 1.81× |

QPS on this laptop drifts ~±20% between sessions (ADR 0017): compare the ratios, which come from one interleaved run.
