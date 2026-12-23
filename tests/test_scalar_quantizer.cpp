// int8 scalar quantization (B8, ADR 0030). The tests pin the arithmetic with the lesson's worked example, the error
// bound (at most step / 2 inside the training range), the edges (the range ends map to 0 and 255, a constant
// dimension, clamping and its count), that the asymmetric distance equals the distance to the decoded vector, and
// that bad input is rejected.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "vsearch/distance.hpp"
#include "vsearch/scalar_quantizer.hpp"

using vsearch::ScalarQuantizer;

namespace {

std::vector<float> random_rows(std::size_t n, std::size_t dim, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  std::vector<float> rows(n * dim);
  for (float& x : rows) x = normal(rng);
  return rows;
}

}  // namespace

TEST(ScalarQuantizer, TheWorkedExampleFromTheLesson) {
  // A SIFT-1M dimension: values 0..218, so step = 218 / 255 = 0.8549.
  const ScalarQuantizer q = ScalarQuantizer::train(std::vector<float>{0.0f, 218.0f}, 1);
  EXPECT_FLOAT_EQ(q.lo()[0], 0.0f);
  EXPECT_FLOAT_EQ(q.step()[0], 218.0f / 255.0f);
  const float inputs[] = {100.0f, 1.0f, 218.0f};
  const int codes[] = {117, 1, 255};
  const float decoded[] = {100.0235f, 0.8549f, 218.0f};  // 117 x 218/255, 1 x 218/255, 255 x 218/255
  for (int i = 0; i < 3; ++i) {
    std::uint8_t code[1];
    float out[1];
    EXPECT_EQ(q.encode(std::span(&inputs[i], 1), code), 0u);
    EXPECT_EQ(code[0], codes[i]) << inputs[i];
    q.decode(code, out);
    EXPECT_NEAR(out[0], decoded[i], 0.0001f) << inputs[i];
  }
}

TEST(ScalarQuantizer, EveryTrainingValueComesBackWithinHalfAStep) {
  const std::size_t dim = 37, n = 500;
  const std::vector<float> rows = random_rows(n, dim, 7);
  const ScalarQuantizer q = ScalarQuantizer::train(rows, dim);
  std::vector<std::uint8_t> code(dim);
  std::vector<float> out(dim);
  for (std::size_t i = 0; i < n; ++i) {
    const std::span<const float> v(rows.data() + i * dim, dim);
    ASSERT_EQ(q.encode(v, code), 0u) << "row " << i;  // training data is never clamped
    q.decode(code, out);
    for (std::size_t d = 0; d < dim; ++d) {
      ASSERT_LE(std::abs(out[d] - v[d]), q.step()[d] * 0.5f * 1.0001f + 1e-6f) << "row " << i << " dim " << d;
    }
  }
}

TEST(ScalarQuantizer, TheRangeEndsAreCodesZeroAnd255) {
  const std::size_t dim = 5;
  const std::vector<float> rows = random_rows(200, dim, 11);
  const ScalarQuantizer q = ScalarQuantizer::train(rows, dim);
  std::vector<float> lo(dim, std::numeric_limits<float>::max()), hi(dim, std::numeric_limits<float>::lowest());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    lo[i % dim] = std::min(lo[i % dim], rows[i]);
    hi[i % dim] = std::max(hi[i % dim], rows[i]);
  }
  std::vector<std::uint8_t> code(dim);
  q.encode(lo, code);
  for (const std::uint8_t c : code) EXPECT_EQ(c, 0);
  q.encode(hi, code);
  for (const std::uint8_t c : code) EXPECT_EQ(c, 255);
}

TEST(ScalarQuantizer, EightBitDataWithRange255RoundTripsExactly) {
  // Like SIFT's descriptors: whole numbers; with lo 0 and hi 255 the step is exactly 1, so nothing is lost.
  std::vector<float> rows;
  for (int v = 0; v <= 255; ++v) rows.push_back(static_cast<float>(v));
  const ScalarQuantizer q = ScalarQuantizer::train(rows, 1);
  for (const float x : rows) {
    std::uint8_t code[1];
    float out[1];
    q.encode(std::span(&x, 1), code);
    q.decode(code, out);
    EXPECT_EQ(out[0], x);
  }
}

TEST(ScalarQuantizer, ValuesOutsideTheRangeAreClampedAndCounted) {
  const ScalarQuantizer q({0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f});  // range 0..255 in each dimension
  std::uint8_t code[3];
  // 255.4 is within half a step of the end: not clamped. 300 and -2 are clamped.
  EXPECT_EQ(q.encode(std::vector<float>{255.4f, 300.0f, -2.0f}, code), 2u);
  EXPECT_EQ(code[0], 255);
  EXPECT_EQ(code[1], 255);
  EXPECT_EQ(code[2], 0);
  EXPECT_EQ(q.encode(std::vector<float>{-0.4f, 10.0f, 255.0f}, code), 0u);
}

TEST(ScalarQuantizer, AConstantDimensionHasStepZeroAndDecodesExactly) {
  const ScalarQuantizer q = ScalarQuantizer::train(std::vector<float>{4.5f, 1.0f, 4.5f, 2.0f}, 2);
  EXPECT_EQ(q.step()[0], 0.0f);
  std::uint8_t code[2];
  float out[2];
  EXPECT_EQ(q.encode(std::vector<float>{4.5f, 1.5f}, code), 0u);
  EXPECT_EQ(code[0], 0);
  q.decode(code, out);
  EXPECT_EQ(out[0], 4.5f);
  EXPECT_EQ(q.encode(std::vector<float>{4.0f, 1.5f}, code), 1u);  // a new value in the constant dimension
}

TEST(ScalarQuantizer, AsymmetricDistanceEqualsTheDistanceToTheDecodedVector) {
  const std::size_t dim = 128;
  const std::vector<float> rows = random_rows(300, dim, 3);
  const ScalarQuantizer q = ScalarQuantizer::train(rows, dim);
  const std::vector<float> queries = random_rows(20, dim, 4);
  std::vector<std::uint8_t> code(dim);
  std::vector<float> decoded(dim);
  for (std::size_t i = 0; i < 300; ++i) {
    q.encode(std::span(rows.data() + i * dim, dim), code);
    q.decode(code, decoded);
    for (std::size_t j = 0; j < 20; ++j) {
      const std::span<const float> query(queries.data() + j * dim, dim);
      const float exact = vsearch::l2_squared(query, decoded);  // different summation order: not bit-identical
      ASSERT_NEAR(q.l2_squared(query, code), exact, exact * 1e-5f) << i << " " << j;
    }
  }
}

TEST(ScalarQuantizer, RejectsBadInput) {
  EXPECT_THROW(ScalarQuantizer::train(std::vector<float>{1.0f}, 0), std::invalid_argument);
  EXPECT_THROW(ScalarQuantizer::train(std::vector<float>{}, 2), std::invalid_argument);
  EXPECT_THROW(ScalarQuantizer::train(std::vector<float>{1.0f, 2.0f, 3.0f}, 2), std::invalid_argument);
  EXPECT_THROW(ScalarQuantizer::train(std::vector<float>{1.0f, std::nanf("")}, 2), std::invalid_argument);
  EXPECT_THROW(ScalarQuantizer::train(std::vector<float>{-3e38f, 3e38f}, 1), std::invalid_argument);  // overflow
  EXPECT_THROW(ScalarQuantizer({}, {}), std::invalid_argument);
  EXPECT_THROW(ScalarQuantizer({0.0f}, {1.0f, 1.0f}), std::invalid_argument);
  EXPECT_THROW(ScalarQuantizer({0.0f}, {-1.0f}), std::invalid_argument);
  EXPECT_THROW(ScalarQuantizer({0.0f}, {std::numeric_limits<float>::infinity()}), std::invalid_argument);

  const ScalarQuantizer q({0.0f, 0.0f}, {1.0f, 1.0f});
  std::uint8_t code2[2], code3[3];
  float out2[2];
  EXPECT_THROW(q.encode(std::vector<float>{1.0f}, code2), std::invalid_argument);
  EXPECT_THROW(q.encode(std::vector<float>{1.0f, 2.0f}, code3), std::invalid_argument);
  EXPECT_THROW(q.encode(std::vector<float>{1.0f, std::numeric_limits<float>::infinity()}, code2),
               std::invalid_argument);
  EXPECT_THROW(q.decode(code3, out2), std::invalid_argument);
}
