#include "vsearch/brute_force_index.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "vsearch/distance.hpp"

using vsearch::BruteForceIndex;
using vsearch::Metric;
using vsearch::SearchResult;
using vsearch::VectorId;

namespace {

std::vector<VectorId> ids_of(const std::vector<SearchResult>& results) {
  std::vector<VectorId> ids;
  for (const auto& r : results) ids.push_back(r.id);
  return ids;
}

}  // namespace

TEST(BruteForceIndex, EmptyIndexReturnsNothing) {
  const BruteForceIndex index(2, Metric::kL2);
  EXPECT_TRUE(index.search(std::vector<float>{0.0f, 0.0f}, 5).empty());
}

TEST(BruteForceIndex, FindsTheClosestPointsInOrder) {
  BruteForceIndex index(2, Metric::kL2);
  index.add(10, std::vector<float>{0.0f, 0.0f});
  index.add(11, std::vector<float>{5.0f, 5.0f});
  index.add(12, std::vector<float>{1.0f, 0.0f});
  index.add(13, std::vector<float>{0.0f, 3.0f});

  const auto results = index.search(std::vector<float>{0.9f, 0.1f}, 3);
  EXPECT_EQ(ids_of(results), (std::vector<VectorId>{12, 10, 13}));
  EXPECT_FLOAT_EQ(results[0].distance, 0.02f);  // 0.1^2 + 0.1^2
}

TEST(BruteForceIndex, KLargerThanTheIndexReturnsEverything) {
  BruteForceIndex index(1, Metric::kL2);
  index.add(1, std::vector<float>{1.0f});
  index.add(2, std::vector<float>{2.0f});
  EXPECT_EQ(index.search(std::vector<float>{0.0f}, 100).size(), 2u);
}

TEST(BruteForceIndex, KZeroReturnsNothing) {
  BruteForceIndex index(1, Metric::kL2);
  index.add(1, std::vector<float>{1.0f});
  EXPECT_TRUE(index.search(std::vector<float>{0.0f}, 0).empty());
}

TEST(BruteForceIndex, EqualDistancesAreOrderedById) {
  BruteForceIndex index(1, Metric::kL2);
  index.add(7, std::vector<float>{-1.0f});  // all three are at distance 1 from the query
  index.add(3, std::vector<float>{1.0f});
  index.add(5, std::vector<float>{1.0f});
  EXPECT_EQ(ids_of(index.search(std::vector<float>{0.0f}, 2)), (std::vector<VectorId>{3, 5}));
}

TEST(BruteForceIndex, InnerProductRanksTheLargestProductFirst) {
  BruteForceIndex index(2, Metric::kInnerProduct);
  index.add(1, std::vector<float>{1.0f, 0.0f});
  index.add(2, std::vector<float>{0.0f, 1.0f});
  index.add(3, std::vector<float>{3.0f, 0.0f});  // largest product with the query, though farthest in L2

  const auto results = index.search(std::vector<float>{1.0f, 0.0f}, 3);
  EXPECT_EQ(ids_of(results), (std::vector<VectorId>{3, 1, 2}));
  EXPECT_FLOAT_EQ(results[0].distance, -3.0f);  // negated, so smaller is still closer
}

TEST(BruteForceIndex, RejectsBadInput) {
  EXPECT_THROW(BruteForceIndex(0, Metric::kL2), std::invalid_argument);

  BruteForceIndex index(2, Metric::kL2);
  index.add(1, std::vector<float>{0.0f, 0.0f});
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  EXPECT_THROW(index.add(2, std::vector<float>{1.0f}), std::invalid_argument);        // wrong length
  EXPECT_THROW(index.add(1, std::vector<float>{1.0f, 1.0f}), std::invalid_argument);  // duplicate id
  EXPECT_THROW(index.add(2, std::vector<float>{nan, 1.0f}), std::invalid_argument);
  EXPECT_THROW(index.add(2, std::vector<float>{1.0f, inf}), std::invalid_argument);
  EXPECT_THROW(index.search(std::vector<float>{1.0f, 2.0f, 3.0f}, 1), std::invalid_argument);
  EXPECT_THROW(index.search(std::vector<float>{nan, 0.0f}, 1), std::invalid_argument);

  EXPECT_EQ(index.size(), 1u);  // failed adds change nothing
  EXPECT_FALSE(index.contains(2));
}

TEST(BruteForceIndex, AddCopiesTheVector) {
  BruteForceIndex index(1, Metric::kL2);
  std::vector<float> v{5.0f};
  index.add(1, v);
  v[0] = 0.0f;  // changing the caller's buffer must not change the index
  EXPECT_FLOAT_EQ(index.search(std::vector<float>{0.0f}, 1)[0].distance, 25.0f);
}

// The heap-based top-k must give exactly what a full sort gives, on random data and both metrics.
class BruteForceMatchesFullSort : public ::testing::TestWithParam<Metric> {};

TEST_P(BruteForceMatchesFullSort, OnRandomData) {
  const Metric metric = GetParam();
  constexpr std::size_t kDim = 16, kCount = 2000, kQueries = 50;
  std::mt19937 rng(42);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_int_distribution<int> coarse(-2, 2);  // few distinct values: many exact ties

  for (const bool with_ties : {false, true}) {
    BruteForceIndex index(kDim, metric);
    std::vector<std::vector<float>> data(kCount, std::vector<float>(kDim));
    for (auto& v : data) {
      for (auto& x : v) x = with_ties ? static_cast<float>(coarse(rng)) : normal(rng);
    }
    std::vector<std::size_t> order(kCount);  // add in shuffled id order: insertion order must not decide ties
    for (std::size_t i = 0; i < kCount; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rng);
    for (const std::size_t i : order) index.add(static_cast<VectorId>(i), data[i]);

    for (std::size_t q = 0; q < kQueries; ++q) {
      std::vector<float> query(kDim);
      for (auto& x : query) x = with_ties ? static_cast<float>(coarse(rng)) : normal(rng);

      std::vector<SearchResult> expected;
      for (std::size_t i = 0; i < kCount; ++i) {
        const float d = metric == Metric::kL2 ? vsearch::l2_squared(query, data[i])
                                              : -vsearch::inner_product(query, data[i]);
        expected.push_back({static_cast<VectorId>(i), d});
      }
      std::sort(expected.begin(), expected.end(), [](const SearchResult& a, const SearchResult& b) {
        return a.distance != b.distance ? a.distance < b.distance : a.id < b.id;
      });

      for (const std::size_t k : {std::size_t{1}, std::size_t{10}, std::size_t{100}}) {
        const std::vector<SearchResult> want(expected.begin(),
                                             expected.begin() + static_cast<std::ptrdiff_t>(k));
        ASSERT_EQ(index.search(query, k), want) << "ties=" << with_ties << " query=" << q << " k=" << k;
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Metrics, BruteForceMatchesFullSort,
                         ::testing::Values(Metric::kL2, Metric::kInnerProduct),
                         [](const ::testing::TestParamInfo<Metric>& param_info) {
                           return param_info.param == Metric::kL2 ? "L2" : "InnerProduct";
                         });
