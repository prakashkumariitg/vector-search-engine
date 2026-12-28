SIFT-1M, M 16, efC 200 (saved index), one thread; 300,000 of 1,000,000 ids deleted (30%, seed 1) in 0.109 s; 700,000 live; median of 3 passes

| efSearch | recall before | recall after (new truth) | recall after (old truth) | QPS before | QPS after | after ÷ before | deleted ids returned |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.8368 | 0.8715 | 0.6198 | 10,231 | 6,690 | 0.65× | 0 |
| 30 | 0.8942 | 0.9214 | 0.6518 | 7,773 | 5,420 | 0.70× | 0 |
| 40 | 0.9264 | 0.9472 | 0.6675 | 6,289 | 4,344 | 0.69× | 0 |
| 60 | 0.9584 | 0.9725 | 0.6827 | 4,568 | 3,115 | 0.68× | 0 |
| 80 | 0.9740 | 0.9838 | 0.6898 | 3,659 | 2,548 | 0.70× | 0 |
| 120 | 0.9877 | 0.9927 | 0.6949 | 2,572 | 1,806 | 0.70× | 0 |
| 200 | 0.9955 | 0.9971 | 0.6976 | 1,653 | 1,153 | 0.70× | 0 |

At equal recall@10 (each against its own truth), interpolated:

| recall | QPS before | QPS after | after ÷ before |
|---:|---:|---:|---:|
| 0.93 | 6,068 | 5,034 | 0.83× |
| 0.95 | 4,967 | 4,188 | 0.84× |
| 0.97 | 3,871 | 3,217 | 0.83× |
| 0.99 | 2,254 | 2,004 | 0.89× |
