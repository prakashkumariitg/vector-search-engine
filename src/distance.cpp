#include "vsearch/distance.hpp"

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "distance_kernels.hpp"

#if defined(VSEARCH_HAVE_AVX2_KERNEL)
#if defined(_MSC_VER)
#include <immintrin.h>  // _xgetbv
#include <intrin.h>     // __cpuid, __cpuidex
#else
#include <cpuid.h>
#endif
#endif

namespace vsearch {
namespace detail {
namespace {

// The fixed reduction tree (distance_kernels.hpp), on 32 scalar lanes.
float reduce(const float (&acc)[kLanes]) {
  float r[8], t4[4], t2[2];
  for (int i = 0; i < 8; ++i) r[i] = (acc[i] + acc[8 + i]) + (acc[16 + i] + acc[24 + i]);
  for (int i = 0; i < 4; ++i) t4[i] = r[i] + r[i + 4];
  for (int i = 0; i < 2; ++i) t2[i] = t4[i] + t4[i + 2];
  return t2[0] + t2[1];
}

}  // namespace

float l2_squared_scalar(const float* a, const float* b, std::size_t n) {
  float acc[kLanes] = {};
  const std::size_t full = n - n % kLanes;
  for (std::size_t i = 0; i < full; i += kLanes) {
    for (std::size_t j = 0; j < kLanes; ++j) {
      const float d = a[i + j] - b[i + j];
      acc[j] += d * d;
    }
  }
  float s = reduce(acc);
  for (std::size_t i = full; i < n; ++i) {
    const float d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

float l2_squared_code_scalar(const float* q, const std::uint8_t* code, const float* lo, const float* step,
                             std::size_t n) {
  float acc[kLanes] = {};
  const std::size_t full = n - n % kLanes;
  for (std::size_t i = 0; i < full; i += kLanes) {
    for (std::size_t j = 0; j < kLanes; ++j) {
      const float d = q[i + j] - (lo[i + j] + static_cast<float>(code[i + j]) * step[i + j]);
      acc[j] += d * d;
    }
  }
  float s = reduce(acc);
  for (std::size_t i = full; i < n; ++i) {
    const float d = q[i] - (lo[i] + static_cast<float>(code[i]) * step[i]);
    s += d * d;
  }
  return s;
}

float inner_product_scalar(const float* a, const float* b, std::size_t n) {
  float acc[kLanes] = {};
  const std::size_t full = n - n % kLanes;
  for (std::size_t i = 0; i < full; i += kLanes) {
    for (std::size_t j = 0; j < kLanes; ++j) acc[j] += a[i + j] * b[i + j];
  }
  float s = reduce(acc);
  for (std::size_t i = full; i < n; ++i) s += a[i] * b[i];
  return s;
}

bool cpu_has_avx2() {
#if defined(VSEARCH_HAVE_AVX2_KERNEL)
  unsigned int r1[4] = {}, r7[4] = {};  // eax, ebx, ecx, edx of CPUID leaves 1 and 7
#if defined(_MSC_VER)
  int v[4];
  __cpuid(v, 0);
  if (v[0] < 7) return false;
  __cpuid(v, 1);
  for (int i = 0; i < 4; ++i) r1[i] = static_cast<unsigned int>(v[i]);
  __cpuidex(v, 7, 0);
  for (int i = 0; i < 4; ++i) r7[i] = static_cast<unsigned int>(v[i]);
#else
  if (__get_cpuid_max(0, nullptr) < 7) return false;
  __get_cpuid(1, &r1[0], &r1[1], &r1[2], &r1[3]);
  __get_cpuid_count(7, 0, &r7[0], &r7[1], &r7[2], &r7[3]);
#endif
  const bool osxsave = (r1[2] >> 27) & 1u, avx = (r1[2] >> 28) & 1u, avx2 = (r7[1] >> 5) & 1u;
  if (!osxsave || !avx || !avx2) return false;
  // The OS must save the xmm and ymm registers on a context switch (XCR0 bits 1 and 2), or using them corrupts
  // other programs' state.
#if defined(_MSC_VER)
  const unsigned long long xcr0 = _xgetbv(0);
#else
  unsigned int lo = 0, hi = 0;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  const unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
  return (xcr0 & 6u) == 6u;
#else
  return false;  // not x86-64, or built without the AVX2 kernel
#endif
}

}  // namespace detail

namespace {

struct KernelTable {
  Kernel kind;
  float (*l2)(const float*, const float*, std::size_t);
  float (*ip)(const float*, const float*, std::size_t);
  float (*l2_code)(const float*, const std::uint8_t*, const float*, const float*, std::size_t);
};

constexpr KernelTable kScalarTable{Kernel::kScalar, detail::l2_squared_scalar, detail::inner_product_scalar,
                                   detail::l2_squared_code_scalar};
#if defined(VSEARCH_HAVE_AVX2_KERNEL)
constexpr KernelTable kAvx2Table{Kernel::kAvx2, detail::l2_squared_avx2, detail::inner_product_avx2,
                                 detail::l2_squared_code_avx2};
#endif

const KernelTable& table_for(Kernel kernel) {
  if (kernel == Kernel::kScalar) return kScalarTable;
  if (!detail::cpu_has_avx2()) throw std::invalid_argument("this CPU or OS can't run the AVX2 kernel");
#if defined(VSEARCH_HAVE_AVX2_KERNEL)
  return kAvx2Table;
#else
  throw std::invalid_argument("built without the AVX2 kernel");
#endif
}

// The start-up choice: VSEARCH_KERNEL if set ("scalar" or "avx2"), else the best this machine supports.
const KernelTable* initial_table() {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)  // MSVC deprecates std::getenv (thread safety of the environment); a read is fine
#endif
  const char* env = std::getenv("VSEARCH_KERNEL");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
  if (env == nullptr || *env == '\0') return &table_for(best_kernel());
  const std::string want = env;
  if (want == "scalar") return &kScalarTable;
  if (want == "avx2") return &table_for(Kernel::kAvx2);
  throw std::invalid_argument("VSEARCH_KERNEL must be scalar or avx2, not '" + want + "'");
}

std::atomic<const KernelTable*>& active() {
  static std::atomic<const KernelTable*> table{initial_table()};  // initialised once, thread-safe
  return table;
}

}  // namespace

Kernel best_kernel() { return detail::cpu_has_avx2() ? Kernel::kAvx2 : Kernel::kScalar; }
Kernel active_kernel() { return active().load(std::memory_order_relaxed)->kind; }
void set_kernel(Kernel kernel) { active().store(&table_for(kernel), std::memory_order_relaxed); }
const char* kernel_name(Kernel kernel) { return kernel == Kernel::kAvx2 ? "avx2" : "scalar"; }

float l2_squared(std::span<const float> a, std::span<const float> b) {
  assert(a.size() == b.size());
  return active().load(std::memory_order_relaxed)->l2(a.data(), b.data(), a.size());
}

float inner_product(std::span<const float> a, std::span<const float> b) {
  assert(a.size() == b.size());
  return active().load(std::memory_order_relaxed)->ip(a.data(), b.data(), a.size());
}

}  // namespace vsearch

namespace vsearch::detail {

float l2_squared_code(const float* q, const std::uint8_t* code, const float* lo, const float* step, std::size_t n) {
  return active().load(std::memory_order_relaxed)->l2_code(q, code, lo, step, n);
}

}  // namespace vsearch::detail
