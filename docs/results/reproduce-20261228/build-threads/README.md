# Build time by thread count (28 Dec 2026)

`sift`, M 16, efConstruction 200, add_many; 3 builds per thread count, interleaved, not pinned.
Environment: GCC 15.2.0; NDEBUG, optimised; 64-bit; 16 logical CPUs usable by this process; distance kernel avx2 (best here: avx2)
CPU load before runs: 6–63%

| build threads | build s, median (min–max) | speed-up vs 1 | per thread | unreachable nodes | recall ef 40 | recall ef 80 | recall ef 200 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 750.9 (748.0–759.7; range 2%) | 1.00× | 100% | 3/3/3 | 0.9271/0.9271/0.9271 | 0.9744/0.9744/0.9744 | 0.9956/0.9956/0.9956 |
| 4 | 224.5 (223.5–225.8; range 1%) | 3.34× | 84% | 19/13/15 | 0.9270/0.9270/0.9270 | 0.9742/0.9742/0.9742 | 0.9956/0.9955/0.9956 |
| 8 | 133.3 (133.0–133.6; range 0%) | 5.63× | 70% | 24/32/29 | 0.9265/0.9268/0.9269 | 0.9741/0.9743/0.9742 | 0.9955/0.9955/0.9955 |
| 16 | 92.7 (92.4–93.2; range 1%) | 8.10× | 51% | 43/49/40 | 0.9263/0.9265/0.9265 | 0.9740/0.9741/0.9740 | 0.9955/0.9955/0.9955 |

Unreachable nodes and recall: one value per build, in run order.
