#pragma once

// The distance kernels behind l2_squared and inner_product (ADR 0023). Private to the library.
//
// Both kernels add in one fixed order, so their results are bit-identical:
//  1. 32 lanes: lane j accumulates elements j, j + 32, j + 64, ... of each full block of 32 (in AVX2: 4 registers
//     of 8 lanes; register k lane i is lane 8k + i);
//  2. reduce: r[i] = (acc[i] + acc[8+i]) + (acc[16+i] + acc[24+i]) for i < 8; t4[i] = r[i] + r[i+4] for i < 4;
//     t2[i] = t4[i] + t4[i+2] for i < 2; s = t2[0] + t2[1];
//  3. the tail (n % 32 elements), added to s one at a time, in order.
// No fused multiply-add in either (it rounds once instead of twice), and both files are compiled with
// -ffp-contract=off so the compiler can't fuse one either.
//
// Raw pointers, not std::span: the AVX2 file must not instantiate any inline function or template that other
// files also use, or the linker could keep its AVX2-compiled copy for the whole program.

#include <cstddef>

namespace vsearch::detail {

inline constexpr std::size_t kLanes = 32;

float l2_squared_scalar(const float* a, const float* b, std::size_t n);
float inner_product_scalar(const float* a, const float* b, std::size_t n);

#if defined(VSEARCH_HAVE_AVX2_KERNEL)
float l2_squared_avx2(const float* a, const float* b, std::size_t n);
float inner_product_avx2(const float* a, const float* b, std::size_t n);
#endif

bool cpu_has_avx2();  // CPUID says AVX2 and XGETBV says the OS saves the ymm registers

}  // namespace vsearch::detail
