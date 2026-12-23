SIFT-1M, M 16, efC 200 (saved index), one thread; 100,000 of 1,000,000 ids deleted (10%, seed 1) in 0.044 s; 900,000 live; median of 3 passes

| efSearch | recall before | recall after (new truth) | recall after (old truth) | QPS before | QPS after | after ÷ before | deleted ids returned |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.8366 | 0.8477 | 0.7665 | 9,612 | 7,888 | 0.82× | 0 |
| 30 | 0.8945 | 0.9030 | 0.8150 | 7,492 | 6,042 | 0.81× | 0 |
| 40 | 0.9265 | 0.9330 | 0.8410 | 6,055 | 4,962 | 0.82× | 0 |
| 60 | 0.9581 | 0.9636 | 0.8673 | 4,368 | 3,695 | 0.85× | 0 |
| 80 | 0.9740 | 0.9775 | 0.8792 | 3,496 | 2,873 | 0.82× | 0 |
| 120 | 0.9878 | 0.9893 | 0.8896 | 2,437 | 2,121 | 0.87× | 0 |
| 200 | 0.9955 | 0.9959 | 0.8953 | 1,595 | 1,366 | 0.86× | 0 |

At equal recall@10 (each against its own truth), interpolated:

| recall | QPS before | QPS after | after ÷ before |
|---:|---:|---:|---:|
| 0.93 | 5,838 | 5,060 | 0.87× |
| 0.95 | 4,747 | 4,212 | 0.89× |
| 0.97 | 3,696 | 3,291 | 0.89× |
| 0.99 | 2,155 | 2,019 | 0.94× |
