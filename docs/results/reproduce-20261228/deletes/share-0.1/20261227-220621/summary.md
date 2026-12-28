SIFT-1M, M 16, efC 200 (saved index), one thread; 100,000 of 1,000,000 ids deleted (10%, seed 1) in 0.035 s; 900,000 live; median of 3 passes

| efSearch | recall before | recall after (new truth) | recall after (old truth) | QPS before | QPS after | after ÷ before | deleted ids returned |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.8368 | 0.8481 | 0.7669 | 9,793 | 7,562 | 0.77× | 0 |
| 30 | 0.8942 | 0.9027 | 0.8148 | 7,395 | 6,013 | 0.81× | 0 |
| 40 | 0.9264 | 0.9331 | 0.8412 | 6,168 | 5,049 | 0.82× | 0 |
| 60 | 0.9584 | 0.9637 | 0.8675 | 4,566 | 3,896 | 0.85× | 0 |
| 80 | 0.9740 | 0.9774 | 0.8792 | 3,598 | 3,081 | 0.86× | 0 |
| 120 | 0.9877 | 0.9892 | 0.8895 | 2,575 | 2,201 | 0.85× | 0 |
| 200 | 0.9955 | 0.9958 | 0.8953 | 1,648 | 1,405 | 0.85× | 0 |

At equal recall@10 (each against its own truth), interpolated:

| recall | QPS before | QPS after | after ÷ before |
|---:|---:|---:|---:|
| 0.93 | 5,964 | 5,141 | 0.86× |
| 0.95 | 4,940 | 4,376 | 0.89× |
| 0.97 | 3,823 | 3,498 | 0.92× |
| 0.99 | 2,254 | 2,081 | 0.92× |
