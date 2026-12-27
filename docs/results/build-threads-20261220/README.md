# Build time by thread count (20 Dec 2026)

`sift`, M 16, efConstruction 200, add_many; 3 builds per thread count, interleaved, not pinned.
Environment: GCC 14.2.0; NDEBUG, optimised; 64-bit; 16 logical CPUs usable by this process; distance kernel avx2 (best here: avx2)
CPU load before runs: 0–8%

| build threads | build s, median (min–max) | speed-up vs 1 | per thread | unreachable nodes | recall ef 40 | recall ef 80 | recall ef 200 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 650.3 (639.0–1011.0; range 57%) | 1.00× | 100% | 3/3/3 | 0.9271/0.9271/0.9271 | 0.9744/0.9744/0.9744 | 0.9956/0.9956/0.9956 |
| 4 | 191.0 (190.3–213.6; range 12%) | 3.41× | 85% | 13/16/12 | 0.9269/0.9269/0.9269 | 0.9742/0.9742/0.9742 | 0.9955/0.9956/0.9956 |
| 8 | 125.2 (125.1–125.3; range 0%) | 5.19× | 65% | 25/23/23 | 0.9267/0.9267/0.9268 | 0.9741/0.9741/0.9742 | 0.9955/0.9956/0.9955 |
| 16 | 83.4 (83.0–84.1; range 1%) | 7.79× | 49% | 43/35/37 | 0.9264/0.9266/0.9263 | 0.9740/0.9741/0.9740 | 0.9955/0.9955/0.9955 |

Unreachable nodes and recall: one value per build, in run order.
