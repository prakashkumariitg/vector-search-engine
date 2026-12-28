16 search thread(s), not pinned; median QPS over 3 runs (min-max); ratios are to float32, of medians

| configuration | row | recall float | recall r0 | recall r20 | recall drop | QPS float | QPS r0 | QPS r20 | QPS drop | r0 ÷ float | r20 ÷ float | drop ÷ float |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clustered 100k HNSW (loaded) | ef 20 | 0.9820 | 0.9500 | 0.9840 | 0.9500 | 44,497 (26,190–46,391) | 48,664 (44,202–48,875) | 48,205 (43,597–49,882) | 47,874 (47,500–48,154) | 1.09× | 1.08× | 1.08× |
| clustered 100k HNSW (loaded) | ef 40 | 1.0000 | 0.9640 | 1.0000 | 0.9640 | 45,242 (36,676–46,359) | 47,325 (46,615–49,725) | 49,330 (43,818–49,362) | 48,563 (48,558–49,560) | 1.05× | 1.09× | 1.07× |
| clustered 100k HNSW (loaded) | ef 100 | 1.0000 | 0.9640 | 1.0000 | 0.9640 | 38,894 (38,190–39,441) | 46,564 (46,063–48,475) | 46,532 (39,436–47,311) | 47,978 (44,958–48,063) | 1.20× | 1.20× | 1.23× |
| SIFT-1M HNSW (loaded) | ef 40 | 0.9264 | 0.9215 | 0.9270 | 0.9215 | 42,331 (42,048–42,648) | 60,190 (59,845–61,390) | 57,882 (57,740–58,058) | 60,996 (60,917–61,262) | 1.42× | 1.37× | 1.44× |
| SIFT-1M HNSW (loaded) | ef 80 | 0.9740 | 0.9657 | 0.9739 | 0.9657 | 23,977 (23,814–23,979) | 35,309 (35,178–35,354) | 34,129 (33,857–34,173) | 33,190 (33,045–35,498) | 1.47× | 1.42× | 1.38× |
| SIFT-1M HNSW (loaded) | ef 200 | 0.9955 | 0.9855 | 0.9954 | 0.9855 | 10,799 (10,407–10,809) | 16,112 (15,488–16,133) | 15,915 (14,239–15,926) | 15,182 (14,839–15,891) | 1.49× | 1.47× | 1.41× |

| configuration | variant | index memory (MiB) | of which int8 codes (MiB) |
|---|---|---:|---:|
| clustered 100k HNSW (loaded) | float | 67.09 | 0.0 |
| clustered 100k HNSW (loaded) | r0 | 79.3 | 12.21 |
| clustered 100k HNSW (loaded) | r20 | 79.3 | 12.21 |
| clustered 100k HNSW (loaded) | drop | 30.47 | 12.21 |
| SIFT-1M HNSW (loaded) | float | 674.14 | 0.0 |
| SIFT-1M HNSW (loaded) | r0 | 796.21 | 122.07 |
| SIFT-1M HNSW (loaded) | r20 | 796.21 | 122.07 |
| SIFT-1M HNSW (loaded) | drop | 307.93 | 122.07 |

CPU load at run starts: 6–28%
