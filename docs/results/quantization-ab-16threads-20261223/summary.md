16 search thread(s), not pinned; median QPS over 3 runs (min-max); ratios are to float32, of medians

| configuration | row | recall float | recall r0 | recall r20 | recall drop | QPS float | QPS r0 | QPS r20 | QPS drop | r0 ÷ float | r20 ÷ float | drop ÷ float |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clustered 100k HNSW (loaded) | ef 20 | 0.9820 | 0.9500 | 0.9840 | 0.9500 | 46,227 (35,608–46,367) | 46,570 (46,470–47,176) | 45,804 (45,499–48,736) | 46,365 (45,988–48,804) | 1.01× | 0.99× | 1.00× |
| clustered 100k HNSW (loaded) | ef 40 | 1.0000 | 0.9640 | 1.0000 | 0.9640 | 45,677 (42,830–45,953) | 47,503 (46,771–48,361) | 47,914 (47,335–49,432) | 48,534 (48,292–48,943) | 1.04× | 1.05× | 1.06× |
| clustered 100k HNSW (loaded) | ef 100 | 1.0000 | 0.9640 | 1.0000 | 0.9640 | 37,760 (37,352–38,390) | 46,320 (45,379–46,941) | 46,272 (45,074–46,605) | 46,250 (45,375–47,266) | 1.23× | 1.23× | 1.22× |
| SIFT-1M HNSW (loaded) | ef 40 | 0.9265 | 0.9214 | 0.9269 | 0.9214 | 41,050 (40,397–41,247) | 58,919 (58,871–59,262) | 56,450 (55,712–56,960) | 58,933 (58,418–59,960) | 1.44× | 1.38× | 1.44× |
| SIFT-1M HNSW (loaded) | ef 80 | 0.9740 | 0.9658 | 0.9740 | 0.9658 | 23,275 (23,167–23,307) | 34,222 (34,206–34,300) | 32,993 (30,847–33,462) | 32,543 (31,675–32,782) | 1.47× | 1.42× | 1.40× |
| SIFT-1M HNSW (loaded) | ef 200 | 0.9955 | 0.9855 | 0.9955 | 0.9855 | 10,094 (10,006–10,429) | 14,871 (14,699–15,820) | 15,334 (15,302–15,566) | 14,762 (14,685–15,540) | 1.47× | 1.52× | 1.46× |

| configuration | variant | index memory (MiB) | of which int8 codes (MiB) |
|---|---|---:|---:|
| clustered 100k HNSW (loaded) | float | 67.0 | 0.0 |
| clustered 100k HNSW (loaded) | r0 | 79.21 | 12.21 |
| clustered 100k HNSW (loaded) | r20 | 79.21 | 12.21 |
| clustered 100k HNSW (loaded) | drop | 30.38 | 12.21 |
| SIFT-1M HNSW (loaded) | float | 673.19 | 0.0 |
| SIFT-1M HNSW (loaded) | r0 | 795.26 | 122.07 |
| SIFT-1M HNSW (loaded) | r20 | 795.26 | 122.07 |
| SIFT-1M HNSW (loaded) | drop | 306.98 | 122.07 |

CPU load at run starts: 6–26%
