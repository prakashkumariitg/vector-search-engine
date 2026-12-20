// The two distance kernels (ADR 0023): bit-identical by construction, each element counted once, accurate, and
// dispatched correctly. Tests that need AVX2 skip on a CPU without it.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "distance_kernels.hpp"
#include "vsearch/distance.hpp"

namespace {

using Fn = float (*)(const float*, const float*, std::size_t);

std::uint32_t bits(float x) { return std::bit_cast<std::uint32_t>(x); }

// Value regimes: small signed values, SIFT-like whole numbers, and magnitudes spread over 40 orders, where the
// summation order changes the result most.
std::vector<float> values(std::mt19937& rng, int regime, std::size_t n) {
  std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
  std::uniform_int_distribution<int> byte(0, 255), exponent(-20, 20);
  std::vector<float> v(n);
  for (float& x : v) {
    if (regime == 0) x = unit(rng);
    if (regime == 1) x = static_cast<float>(byte(rng));
    if (regime == 2) x = unit(rng) * std::pow(10.0f, static_cast<float>(exponent(rng)));
  }
  return v;
}

bool have_avx2() { return vsearch::detail::cpu_has_avx2(); }

}  // namespace

#if defined(VSEARCH_HAVE_AVX2_KERNEL)
// Bit-identical for every length from 0 to 300 (full blocks of 32 and every tail length), three value regimes, and
// misaligned pointers (offset by one float).
TEST(DistanceKernels, Avx2AndScalarAgreeBitForBit) {
  if (!have_avx2()) GTEST_SKIP() << "this CPU has no AVX2";
  struct Pair {
    const char* name;
    Fn scalar, avx2;
  };
  const Pair pairs[] = {{"l2", vsearch::detail::l2_squared_scalar, vsearch::detail::l2_squared_avx2},
                        {"ip", vsearch::detail::inner_product_scalar, vsearch::detail::inner_product_avx2}};
  std::mt19937 rng(7);
  int compared = 0;
  for (int regime = 0; regime < 3; ++regime) {
    for (std::size_t n = 0; n <= 300; ++n) {
      const auto a = values(rng, regime, n + 1), b = values(rng, regime, n + 1);
      for (const Pair& k : pairs) {
        for (std::size_t offset = 0; offset < 2; ++offset) {  // n floats starting at element 0, then at element 1
          const float s = k.scalar(a.data() + offset, b.data() + offset, n);
          const float v = k.avx2(a.data() + offset, b.data() + offset, n);
          ASSERT_EQ(bits(s), bits(v)) << k.name << " n=" << n << " regime " << regime << " offset " << offset
                                      << ": scalar " << s << ", avx2 " << v;
          ++compared;
        }
      }
    }
  }
  RecordProperty("pairs_compared", compared);
  std::cout << "[ info ] " << compared << " (kernel, length, data) cases bit-identical\n";
}
#endif

// Each element is counted exactly once, in every kernel: one coordinate differs by 1 (or one product is 1), every
// position, every length up to 100. Catches a skipped tail, a lane counted twice or a block boundary off by one.
TEST(DistanceKernels, EveryElementCountsExactlyOnce) {
  struct Named {
    std::string name;
    Fn l2, ip;
  };
  std::vector<Named> kernels{{"scalar", vsearch::detail::l2_squared_scalar, vsearch::detail::inner_product_scalar}};
#if defined(VSEARCH_HAVE_AVX2_KERNEL)
  if (have_avx2()) kernels.push_back({"avx2", vsearch::detail::l2_squared_avx2, vsearch::detail::inner_product_avx2});
#endif
  for (const auto& [name, l2, ip] : kernels) {
    for (std::size_t n = 1; n <= 100; ++n) {
      for (std::size_t p = 0; p < n; ++p) {
        std::vector<float> zero(n, 0.0f), one(n, 0.0f), two(n, 0.0f);
        one[p] = 1.0f;
        two[p] = 2.0f;
        ASSERT_EQ(l2(zero.data(), one.data(), n), 1.0f) << name << " n=" << n << " p=" << p;
        ASSERT_EQ(ip(one.data(), two.data(), n), 2.0f) << name << " n=" << n << " p=" << p;
      }
      const std::vector<float> ones(n, 1.0f), threes(n, 3.0f);
      ASSERT_EQ(l2(ones.data(), threes.data(), n), 4.0f * static_cast<float>(n)) << name << " n=" << n;
      ASSERT_EQ(ip(ones.data(), threes.data(), n), 3.0f * static_cast<float>(n)) << name << " n=" << n;
    }
  }
}

// Close to the exact answer (computed in double): within n float roundings of the sum of the terms' sizes.
TEST(DistanceKernels, BothKernelsAreAccurate) {
  const vsearch::Kernel start =
      vsearch::active_kernel();  // restored at the end: VSEARCH_KERNEL=scalar runs stay scalar
  std::mt19937 rng(11);
  for (std::size_t n : {1u, 7u, 32u, 33u, 128u, 960u}) {
    const auto a = values(rng, 0, n), b = values(rng, 0, n);
    double l2 = 0, ip = 0, size_ip = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const double d = static_cast<double>(a[i]) - b[i];
      l2 += d * d;
      ip += static_cast<double>(a[i]) * b[i];
      size_ip += std::abs(static_cast<double>(a[i]) * b[i]);
    }
    const double eps = static_cast<double>(n + 2) * 6e-8;  // ~ n float roundings
    for (const vsearch::Kernel k : {vsearch::Kernel::kScalar, vsearch::Kernel::kAvx2}) {
      if (k == vsearch::Kernel::kAvx2 && !have_avx2()) continue;
      vsearch::set_kernel(k);
      EXPECT_NEAR(vsearch::l2_squared(a, b), l2, eps * l2 + 1e-30) << vsearch::kernel_name(k) << " n=" << n;
      EXPECT_NEAR(vsearch::inner_product(a, b), ip, eps * size_ip + 1e-30) << vsearch::kernel_name(k) << " n=" << n;
    }
  }
  vsearch::set_kernel(start);
}

// What runs: the best kernel unless VSEARCH_KERNEL says otherwise; set_kernel switches, and refuses what the CPU
// can't run.
TEST(DistanceKernels, DispatchFollowsTheCpuAndTheOverride) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)  // std::getenv: a read is fine
#endif
  const char* env = std::getenv("VSEARCH_KERNEL");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
  const bool forced_scalar = env != nullptr && std::string(env) == "scalar";
  const vsearch::Kernel start = vsearch::active_kernel();
  EXPECT_EQ(start, forced_scalar ? vsearch::Kernel::kScalar : vsearch::best_kernel());
  EXPECT_EQ(vsearch::best_kernel(), have_avx2() ? vsearch::Kernel::kAvx2 : vsearch::Kernel::kScalar);
  std::cout << "[ info ] best kernel " << vsearch::kernel_name(vsearch::best_kernel()) << ", running "
            << vsearch::kernel_name(start) << "\n";

  vsearch::set_kernel(vsearch::Kernel::kScalar);
  EXPECT_EQ(vsearch::active_kernel(), vsearch::Kernel::kScalar);
  if (have_avx2()) {
    vsearch::set_kernel(vsearch::Kernel::kAvx2);
    EXPECT_EQ(vsearch::active_kernel(), vsearch::Kernel::kAvx2);
  } else {
    EXPECT_THROW(vsearch::set_kernel(vsearch::Kernel::kAvx2), std::invalid_argument);
    EXPECT_EQ(vsearch::active_kernel(), vsearch::Kernel::kScalar);  // unchanged by the refused call
  }
  vsearch::set_kernel(start);
  EXPECT_STREQ(vsearch::kernel_name(vsearch::Kernel::kAvx2), "avx2");
  EXPECT_STREQ(vsearch::kernel_name(vsearch::Kernel::kScalar), "scalar");
}
