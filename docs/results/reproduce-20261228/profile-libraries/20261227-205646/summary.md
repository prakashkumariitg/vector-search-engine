Counters per query, SIFT-1M, efSearch 80, one thread pinned to CPU 2, 5 passes counted per process

| event | vsearch | hnswlib | faiss |
|---|---:|---:|---:|
| cycles | 675,088 | 656,176 | 669,598 |
| instructions | 506,979 | 351,438 | 292,807 |
| L1-dcache-loads | 226,951 | 180,908 | 166,769 |
| L1-dcache-load-misses | 27,261 | 26,253 | 22,885 |
| l2_cache_req_stat.ls_rd_blk_c | 20,221 | 14,556 | 19,106 |
| ls_dmnd_fills_from_sys.mem_io_local | 3,187 | 8,245 | 8,787 |
| ls_dmnd_fills_from_sys.lcl_l2 | 3,957 | 1,157 | 1,354 |
| ls_dmnd_fills_from_sys.int_cache | 1,104 | 1,024 | 574 |
| ls_hw_pf_dc_fills.mem_io_local | 6,733 | 9,495 | 7,946 |
| ls_sw_pf_dc_fills.mem_io_local | 6,911 | 1,933 | 104 |
| ex_ret_instr | 506,979 | 351,438 | 292,807 |
| IPC | 0.75 | 0.54 | 0.44 |
| L1 miss rate | 12.0% | 14.5% | 13.7% |
