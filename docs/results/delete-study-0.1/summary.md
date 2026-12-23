SIFT-1M, M 16, efC 200 (saved index), one thread; 100,000 of 1,000,000 ids deleted (10%, seed 1) in 0.038 s; 900,000 live; median of 3 passes

| efSearch | recall before | recall after (new truth) | recall after (old truth) | QPS before | QPS after | after ÷ before | deleted ids returned |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | 0.9265 | 0.9330 | 0.8410 | 6,233 | 4,769 | 0.77× | 0 |
| 80 | 0.9740 | 0.9775 | 0.8792 | 3,594 | 2,900 | 0.81× | 0 |
| 200 | 0.9955 | 0.9959 | 0.8953 | 1,632 | 1,363 | 0.84× | 0 |
