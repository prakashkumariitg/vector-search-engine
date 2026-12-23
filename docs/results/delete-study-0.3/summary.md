SIFT-1M, M 16, efC 200 (saved index), one thread; 300,000 of 1,000,000 ids deleted (30%, seed 1) in 0.119 s; 700,000 live; median of 3 passes

| efSearch | recall before | recall after (new truth) | recall after (old truth) | QPS before | QPS after | after ÷ before | deleted ids returned |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | 0.9265 | 0.9470 | 0.6672 | 6,121 | 4,166 | 0.68× | 0 |
| 80 | 0.9740 | 0.9838 | 0.6897 | 3,521 | 2,502 | 0.71× | 0 |
| 200 | 0.9955 | 0.9971 | 0.6976 | 1,613 | 1,141 | 0.71× | 0 |
