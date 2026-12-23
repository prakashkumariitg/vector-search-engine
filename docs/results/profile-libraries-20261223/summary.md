Counters per query, SIFT-1M, efSearch 80, one thread pinned to CPU 2, 5 passes counted per process

| event | vsearch | hnswlib | faiss |
|---|---:|---:|---:|
| cycles | 690,154 | 679,096 | 667,394 |
| instructions | 502,196 | 351,489 | 292,807 |
| L1-dcache-loads | 228,884 | 180,957 | 166,219 |
| L1-dcache-load-misses | 27,305 | 26,367 | 22,634 |
| l2_cache_req_stat.ls_rd_blk_c | 19,696 | 14,926 | 18,634 |
| ls_dmnd_fills_from_sys.mem_io_local | 3,197 | 8,292 | 8,703 |
| ls_dmnd_fills_from_sys.lcl_l2 | 4,066 | 1,184 | 1,356 |
| ls_dmnd_fills_from_sys.int_cache | 1,112 | 1,003 | 565 |
| ls_hw_pf_dc_fills.mem_io_local | 6,684 | 9,734 | 7,965 |
| ls_sw_pf_dc_fills.mem_io_local | 6,753 | 1,948 | 158 |
| ex_ret_instr | 502,196 | 351,489 | 292,807 |
| IPC | 0.73 | 0.52 | 0.44 |
| L1 miss rate | 11.9% | 14.6% | 13.6% |
