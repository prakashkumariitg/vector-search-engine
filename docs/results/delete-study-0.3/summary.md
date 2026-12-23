SIFT-1M, M 16, efC 200 (saved index), one thread; 300,000 of 1,000,000 ids deleted (30%, seed 1) in 0.107 s; 700,000 live; median of 3 passes

| efSearch | recall before | recall after (new truth) | recall after (old truth) | QPS before | QPS after | after ÷ before | deleted ids returned |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.8366 | 0.8715 | 0.6197 | 9,535 | 6,884 | 0.72× | 0 |
| 30 | 0.8945 | 0.9216 | 0.6518 | 7,563 | 5,116 | 0.68× | 0 |
| 40 | 0.9265 | 0.9470 | 0.6672 | 5,957 | 4,365 | 0.73× | 0 |
| 60 | 0.9581 | 0.9725 | 0.6828 | 4,423 | 3,147 | 0.71× | 0 |
| 80 | 0.9740 | 0.9838 | 0.6897 | 3,514 | 2,470 | 0.70× | 0 |
| 120 | 0.9878 | 0.9927 | 0.6949 | 2,495 | 1,752 | 0.70× | 0 |
| 200 | 0.9955 | 0.9971 | 0.6976 | 1,599 | 1,121 | 0.70× | 0 |

At equal recall@10 (each against its own truth), interpolated:

| recall | QPS before | QPS after | after ÷ before |
|---:|---:|---:|---:|
| 0.93 | 5,762 | 4,854 | 0.84× |
| 0.95 | 4,772 | 4,200 | 0.88× |
| 0.97 | 3,722 | 3,249 | 0.87× |
| 0.99 | 2,192 | 1,943 | 0.89× |
