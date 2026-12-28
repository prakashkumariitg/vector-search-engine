1 search thread(s), pinned to one CPU; median QPS over 3 runs (min-max); ratios are to float32, of medians

| configuration | row | recall float | recall r0 | recall r20 | recall r1000 | QPS float | QPS r0 | QPS r20 | QPS r1000 | r0 ÷ float | r20 ÷ float | r1000 ÷ float |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| siftsmall HNSW | ef 20 | 0.9800 | 0.9730 | 0.9800 | 0.9800 | 38,703 (38,655–43,028) | 43,563 (40,178–43,603) | 40,583 (40,507–40,633) | 40,422 (37,002–40,502) | 1.13× | 1.05× | 1.04× |
| siftsmall HNSW | ef 80 | 0.9980 | 0.9880 | 0.9980 | 0.9980 | 12,432 (12,258–13,523) | 13,848 (13,072–13,879) | 13,374 (13,260–13,486) | 12,146 (11,219–12,243) | 1.11× | 1.08× | 0.98× |
| SIFT-1M HNSW (loaded) | ef 40 | 0.9264 | 0.9215 | 0.9270 | 0.9270 | 6,254 (6,229–6,259) | 6,699 (6,339–6,960) | 6,277 (6,138–6,567) | 6,038 (5,996–6,203) | 1.07× | 1.00× | 0.97× |
| SIFT-1M HNSW (loaded) | ef 80 | 0.9740 | 0.9657 | 0.9739 | 0.9739 | 3,532 (3,514–3,639) | 3,938 (3,867–4,018) | 3,749 (3,655–3,765) | 3,497 (3,268–3,517) | 1.11× | 1.06× | 0.99× |
| SIFT-1M HNSW (loaded) | ef 200 | 0.9955 | 0.9855 | 0.9954 | 0.9954 | 1,646 (1,641–1,650) | 1,758 (1,748–1,761) | 1,715 (1,705–1,724) | 1,564 (1,539–1,568) | 1.07× | 1.04× | 0.95× |

| configuration | variant | index memory (MiB) | of which int8 codes (MiB) |
|---|---|---:|---:|
| siftsmall HNSW | float | 6.72 | 0.0 |
| siftsmall HNSW | r0 | 7.94 | 1.22 |
| siftsmall HNSW | r20 | 7.94 | 1.22 |
| siftsmall HNSW | r1000 | 7.94 | 1.22 |
| SIFT-1M HNSW (loaded) | float | 674.14 | 0.0 |
| SIFT-1M HNSW (loaded) | r0 | 796.21 | 122.07 |
| SIFT-1M HNSW (loaded) | r20 | 796.21 | 122.07 |
| SIFT-1M HNSW (loaded) | r1000 | 796.21 | 122.07 |

CPU load at run starts: 6–14%
