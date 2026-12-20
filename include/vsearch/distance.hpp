#pragma once

#include <span>

#include "vsearch/types.hpp"

namespace vsearch {

// Squared Euclidean distance. Smaller = closer. Both spans must have the same length.
float l2_squared(std::span<const float> a, std::span<const float> b);

// Inner product. Larger = closer (for unit vectors this is cosine similarity).
float inner_product(std::span<const float> a, std::span<const float> b);

// The two functions above run one of two kernels, chosen once at start-up (ADR 0023):
//  * kAvx2: 8 floats per instruction, 4 accumulators; only if the CPU has AVX2 and the OS saves its registers;
//  * kScalar: plain C++ that adds in exactly the same order (32 lanes, the same reduction tree, the same tail),
//    so the two give bit-identical results, and any difference is a bug.
// The environment variable VSEARCH_KERNEL=scalar forces the scalar kernel (CI runs the suite both ways).
enum class Kernel { kScalar, kAvx2 };

Kernel best_kernel();    // the fastest kernel this CPU and OS support
Kernel active_kernel();  // the kernel l2_squared and inner_product use now
// Selects a kernel; throws std::invalid_argument if the CPU can't run it. For start-up, tests and benchmarks:
// don't call it while other threads compute distances.
void set_kernel(Kernel kernel);
const char* kernel_name(Kernel kernel);  // "scalar" or "avx2"

// Distance under a metric, with the project's one convention: smaller = closer
// (squared L2; the negated inner product; 1 - cosine, which assumes both vectors are already normalised).
inline float metric_distance(Metric metric, std::span<const float> a, std::span<const float> b) {
  switch (metric) {
    case Metric::kL2:
      return l2_squared(a, b);
    case Metric::kInnerProduct:
      return -inner_product(a, b);
    case Metric::kCosine:
      return 1.0f - inner_product(a, b);
  }
  return 0.0f;  // unreachable: every enumerator is handled above
}

}  // namespace vsearch
