# 23. AVX2 distance kernels, a bit-identical scalar fallback, and run-time dispatch

Date: February session 2, toward gate B5 (done 20 Dec 2026) · Status: accepted

**Later changes** (the decision below is kept as it was made): [ADR 0031](0031-quantized-graph-search.md) added
int8-code kernels in the same summation order (and `src/scalar_quantizer.cpp` joined the `-ffp-contract=off` files).

## Context

Gate B5 asks for an AVX2 distance with a scalar fallback and a run-time CPU check, tested equal to scalar. The old
distance was a loop with one accumulator: each add waited for the previous one, and no SIMD was used (0 AVX
instructions). hnswlib's default build gets its AVX code from `-march=native`, which ties the binary to the build
machine's CPU.

## Decision

1. **Two kernels with one summation order, so "equal" means bit-identical.** Float addition isn't associative, so
   a tolerance would be the usual test, and a tolerance hides small bugs. Instead both kernels add in exactly the
   same order (`src/distance_kernels.hpp`): 32 lanes (AVX2: 4 registers × 8), a fixed reduction tree, then the
   tail one element at a time. Every lane operation is a correctly rounded IEEE operation, the same in a scalar or
   a vector unit, so the results must agree to the last bit.
2. **No fused multiply-add, in either kernel, and `-ffp-contract=off` on both files** (GCC and Clang). FMA rounds
   once instead of twice; GitHub's GCC targets FMA by default and Clang contracts within a statement by default,
   so either could fuse `d * d + acc` behind our back (ADR 0021's checksum story). Giving up FMA costs little here.
3. **Run-time dispatch, one binary for every x86-64 CPU.** Only `src/distance_avx2.cpp` is compiled with `-mavx2`
   (`/arch:AVX2`); the rest of the library stays baseline x86-64 (checked: ymm instructions in that one object
   file only). At start-up the library asks CPUID for AVX2 and XGETBV whether the OS saves the ymm registers, and
   picks the kernel once; calls go through a function pointer (atomic, relaxed). The AVX2 file takes raw pointers
   and includes only `<immintrin.h>`: an inline function or template instantiated there (even `std::span`) could
   be kept by the linker as the program's only copy, with AVX2 instructions in it.
4. **Override and API.** `VSEARCH_KERNEL=scalar|avx2` chooses at start-up (anything else throws: a typo must not
   silently test the other kernel); `set_kernel`, `active_kernel`, `best_kernel`, `kernel_name`;
   `vsearch_bench --kernel` and its `env` line names the kernel.
5. **CI runs the whole C++ suite twice:** normally (AVX2 on every runner) and with `VSEARCH_KERNEL=scalar`, so the
   fallback is tested on machines that would never choose it. Non-x86-64 builds get the scalar kernel only.

## Tests (`tests/test_distance_kernels.cpp`)

- Bit-identical for every length 0–300, three value regimes (small signed, SIFT-like whole numbers, magnitudes
  over 40 orders), aligned and misaligned pointers: 3,612 cases.
- Every element counts exactly once, each kernel, every position, lengths 1–100.
- Both kernels within n float roundings of a double-precision reference.
- Dispatch: the start-up choice follows the CPU and `VSEARCH_KERNEL`; `set_kernel` switches and refuses what the
  CPU can't run.

Planted: FMA allowed in the AVX2 file, the AVX2 reduction pairing registers differently, the scalar kernel folding
32 lanes into 16: each caught **only** by the bit-identity test (the tolerance test passed all three). The AVX2
tail losing its last element: 17 tests. `VSEARCH_KERNEL=scalar` ignored: caught only in the forced-scalar run
(hence the CI step). `set_kernel` not switching: the dispatch test. The XGETBV (OS) check removed: survives, as
it must on a machine whose OS supports AVX; recorded here. My own test bug on the way: the accuracy test restored
the *best* kernel instead of the one it found, so the forced-scalar run silently ran AVX2 after it; the dispatch
test caught it.

## Measured (`docs/results/kernels-20261220`: Windows, GCC 14.2, pinned, 3 interleaved runs; identical recall and distances in every variant)

| | old → 32-lane scalar | scalar → AVX2 | old → AVX2 |
|---|---:|---:|---:|
| SIFT-small brute force | 2.56× | 2.18× | **5.6×** (849 → 4,741 QPS) |
| SIFT-small HNSW, ef 20 (recall 0.980) | 1.79× | 1.43× | **2.55×** (18,190 → 46,414 QPS) |
| SIFT-1M HNSW, ef 80 (recall 0.974) | 1.20× | 1.52× | **1.82×** (1,937 → 3,532 QPS) |
| SIFT-small HNSW build | | | 2.3× (3.02 → 1.32 s) |

- The prediction (ADR 0022) held in total: AVX2 helps SIFT-1M less than SIFT-small (1.8× vs 2.5×), as cache
  misses take a larger share there. **It failed in its parts:** the vector-width step is *larger* at 1M (1.52×
  vs 1.43×); all of the shrinkage is in the accumulator step (1.20× vs 1.79×). Hypothesis, not measured: AVX2
  needs half the instructions per distance, so the out-of-order window reaches further ahead and keeps more cache
  misses in flight. Testing it needs hardware counters (memory-level parallelism, stall cycles).
- About half of the gain on SIFT-small comes from independent accumulators, not AVX2: a one-accumulator AVX2
  kernel would have been credited with both.

## Consequences

- Every number in the README measured before this ADR used the old loop; they are labelled, not silently
  replaced. The hnswlib comparison (ADR 0020) must be re-run: our module now has AVX2 code, and the gap's AVX part
  (≈ 1.25×) was hnswlib's alone.
- Float results on non-integer data change in the last bits compared with the old loop (a different summation
  order). The recall floor (ADR 0021) read 0.8505 / 0.956 / 0.982 under both new kernels, as before.
- Not done: AVX-512 (this CPU has none), FMA kernels (would need their own scalar twin with `std::fma`), the
  memory-level-parallelism hypothesis. (SIFT-1M under the full method: done since, ADR 0022's update.)
