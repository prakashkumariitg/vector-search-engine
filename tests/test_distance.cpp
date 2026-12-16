#include <gtest/gtest.h>

#include <vector>

#include "vsearch/distance.hpp"

using vsearch::inner_product;
using vsearch::l2_squared;

TEST(Distance, L2SquaredOfIdenticalVectorsIsZero) {
  const std::vector<float> a{1.0f, -2.0f, 3.5f};
  EXPECT_FLOAT_EQ(l2_squared(a, a), 0.0f);
}

TEST(Distance, L2SquaredMatchesHandComputedValue) {
  const std::vector<float> a{0.0f, 0.0f};
  const std::vector<float> b{3.0f, 4.0f};
  EXPECT_FLOAT_EQ(l2_squared(a, b), 25.0f);  // 3^2 + 4^2, not the square root
}

TEST(Distance, InnerProductMatchesHandComputedValue) {
  const std::vector<float> a{1.0f, 2.0f, 3.0f};
  const std::vector<float> b{4.0f, -5.0f, 6.0f};
  EXPECT_FLOAT_EQ(inner_product(a, b), 12.0f);  // 4 - 10 + 18
}

TEST(Distance, EmptyVectorsGiveZero) {
  const std::vector<float> empty;
  EXPECT_FLOAT_EQ(l2_squared(empty, empty), 0.0f);
  EXPECT_FLOAT_EQ(inner_product(empty, empty), 0.0f);
}
