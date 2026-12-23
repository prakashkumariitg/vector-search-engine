// AVX2 distance kernels, compiled with -mavx2 (/arch:AVX2) and nothing else in this file: see distance_kernels.hpp
// for the summation order they share with the scalar kernels, and why only <immintrin.h> is included.

#include <immintrin.h>

#include "distance_kernels.hpp"

namespace vsearch::detail {
namespace {

// The fixed reduction tree, on 4 registers of 8 lanes.
inline float reduce(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
  const __m256 r = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));          // r[i], i < 8
  const __m128 t4 = _mm_add_ps(_mm256_castps256_ps128(r), _mm256_extractf128_ps(r, 1));  // r[i] + r[i+4]
  const __m128 t2 = _mm_add_ps(t4, _mm_movehl_ps(t4, t4));                               // t4[i] + t4[i+2]
  return _mm_cvtss_f32(_mm_add_ss(t2, _mm_shuffle_ps(t2, t2, 1)));                       // t2[0] + t2[1]
}

}  // namespace

float l2_squared_avx2(const float* a, const float* b, std::size_t n) {
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  const std::size_t full = n - n % kLanes;
  for (std::size_t i = 0; i < full; i += kLanes) {
    for (int k = 0; k < 4; ++k) {
      const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8 * k), _mm256_loadu_ps(b + i + 8 * k));
      acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(d, d));  // multiply, then add: two roundings, as in scalar
    }
  }
  float s = reduce(acc[0], acc[1], acc[2], acc[3]);
  for (std::size_t i = full; i < n; ++i) {
    const float d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

float l2_squared_code_avx2(const float* q, const std::uint8_t* code, const float* lo, const float* step,
                           std::size_t n) {
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  const std::size_t full = n - n % kLanes;
  for (std::size_t i = 0; i < full; i += kLanes) {
    for (int k = 0; k < 4; ++k) {
      const std::size_t j = i + 8 * static_cast<std::size_t>(k);
      const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code + j));  // 8 codes
      const __m256 c = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));                   // widened to 8 floats
      const __m256 decoded = _mm256_add_ps(_mm256_loadu_ps(lo + j), _mm256_mul_ps(c, _mm256_loadu_ps(step + j)));
      const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(q + j), decoded);
      acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(d, d));
    }
  }
  float s = reduce(acc[0], acc[1], acc[2], acc[3]);
  for (std::size_t i = full; i < n; ++i) {
    const float d = q[i] - (lo[i] + static_cast<float>(code[i]) * step[i]);
    s += d * d;
  }
  return s;
}

float inner_product_avx2(const float* a, const float* b, std::size_t n) {
  __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  const std::size_t full = n - n % kLanes;
  for (std::size_t i = 0; i < full; i += kLanes) {
    for (int k = 0; k < 4; ++k) {
      acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(_mm256_loadu_ps(a + i + 8 * k), _mm256_loadu_ps(b + i + 8 * k)));
    }
  }
  float s = reduce(acc[0], acc[1], acc[2], acc[3]);
  for (std::size_t i = full; i < n; ++i) s += a[i] * b[i];
  return s;
}

}  // namespace vsearch::detail
