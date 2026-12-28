Recall@10 of brute force on int8 codes, re-ranking the best R with float32 (R=10: codes only)

| dataset | n | queries | clamped | max error / step | R=10 | R=20 | R=40 | R=100 | float32 exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SIFT-small | 10,000 | 100 | 0 | 0.500 | 0.9900 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| SIFT-1M | 1,000,000 | 10,000 | 0 | 0.500 | 0.9890 | 0.9994 | 0.9994 | 0.9994 | 0.9992 |
| synthetic float (clustered Gaussian) | 100,000 | 1,000 | 0 | 0.500 | 0.9699 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Bytes per 128-dimension vector: float32 512, int8 codes 128 (4x less), codes kept with float32 for re-ranking 640.
