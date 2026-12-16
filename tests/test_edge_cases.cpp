#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/distance.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/nsw_index.hpp"

using vsearch::BruteForceIndex;
using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::Metric;
using vsearch::NswIndex;
using vsearch::SearchResult;
using vsearch::VectorId;

namespace {

std::vector<std::vector<float>> random_points(std::size_t n, std::size_t dim, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<std::vector<float>> pts(n, std::vector<float>(dim));
  for (auto& p : pts) {
    for (auto& x : p) x = normal(rng);
  }
  return pts;
}

std::vector<float> normalised(std::vector<float> v) {
  double s = 0;
  for (const float x : v) s += static_cast<double>(x) * x;
  for (auto& x : v) x = static_cast<float>(x / std::sqrt(s));
  return v;
}

std::vector<VectorId> ids(const std::vector<SearchResult>& r) {
  std::vector<VectorId> out;
  for (const auto& x : r) out.push_back(x.id);
  return out;
}

}  // namespace

// ---- cosine ----

// Lesson example: a = (3, 4), b = (4, 3): cosine 0.96, so distance 1 - 0.96 = 0.04 = |a^ - b^|^2 / 2 (0.08 / 2).
TEST(Cosine, LessonExampleAndScaleInvariance) {
  BruteForceIndex index(2, Metric::kCosine);
  index.add(1, std::vector<float>{3, 4});
  index.add(2, std::vector<float>{40, 30});  // b scaled by 10: same direction, same cosine
  const auto r = index.search(std::vector<float>{3, 4}, 2);
  ASSERT_EQ(ids(r), (std::vector<VectorId>{1, 2}));
  EXPECT_NEAR(r[0].distance, 0.0f, 1e-6f);
  EXPECT_NEAR(r[1].distance, 0.04f, 1e-6f);
}

// On normalised data, ranking by cosine equals ranking by L2 (|a - b|^2 = 2 - 2 a.b).
TEST(Cosine, RanksLikeL2OnNormalisedVectors) {
  const auto pts = random_points(500, 16, 61);
  BruteForceIndex cosine(16, Metric::kCosine), l2(16, Metric::kL2);
  for (std::size_t i = 0; i < pts.size(); ++i) {
    cosine.add(i, pts[i]);  // normalised inside
    l2.add(i, normalised(pts[i]));
  }
  for (const auto& q : random_points(30, 16, 62)) {
    const auto c = cosine.search(q, 10), e = l2.search(normalised(q), 10);
    EXPECT_EQ(ids(c), ids(e));
    for (std::size_t i = 0; i < c.size(); ++i) EXPECT_NEAR(c[i].distance, e[i].distance / 2, 1e-5f);
  }
}

TEST(Cosine, ZeroVectorIsRejectedByEveryIndexAndLeavesItUnchanged) {
  const std::vector<float> zero{0, 0, 0}, ok{1, 2, 3};
  BruteForceIndex brute(3, Metric::kCosine);
  NswIndex nsw(3, Metric::kCosine);
  HnswIndex hnsw(3, Metric::kCosine);
  EXPECT_THROW(brute.add(1, zero), std::invalid_argument);
  EXPECT_THROW(nsw.add(1, zero), std::invalid_argument);
  EXPECT_THROW(hnsw.add(1, zero), std::invalid_argument);
  EXPECT_EQ(brute.size() + nsw.size() + hnsw.size(), 0u);
  brute.add(1, ok);
  nsw.add(1, ok);
  hnsw.add(1, ok);
  EXPECT_THROW(brute.search(zero, 1), std::invalid_argument);
  EXPECT_THROW(nsw.search(zero, 1, 10), std::invalid_argument);
  EXPECT_THROW(hnsw.search(zero, 1, 10), std::invalid_argument);
  BruteForceIndex l2(3, Metric::kL2);  // zero is fine under L2 and inner product
  EXPECT_NO_THROW(l2.add(1, zero));
}

// Huge but finite values: the length is summed in double, so 3e30^2 doesn't overflow to infinity (which would make
// the inverse length 0 and store a zero vector). All three indexes agree, and the vector finds itself at distance 0.
TEST(Cosine, HugeValuesAndAllIndexesAgree) {
  const std::vector<float> big{3e30f, 4e30f, 0}, other{1, 0, 0}, third{0, 0, 1};
  BruteForceIndex brute(3, Metric::kCosine);
  NswIndex nsw(3, Metric::kCosine);
  HnswIndex hnsw(3, Metric::kCosine);
  for (auto* v : {&big, &other, &third}) {
    const auto id = static_cast<VectorId>(v == &big ? 1 : v == &other ? 2 : 3);
    brute.add(id, *v);
    nsw.add(id, *v);
    hnsw.add(id, *v);
  }
  const std::vector<float> q{3, 4, 0};
  const auto expected = brute.search(q, 3);
  ASSERT_EQ(ids(expected), (std::vector<VectorId>{1, 2, 3}));
  EXPECT_NEAR(expected[0].distance, 0.0f, 1e-6f);
  EXPECT_NEAR(expected[1].distance, 0.4f, 1e-6f);  // cosine with (1,0,0) is 0.6
  EXPECT_EQ(nsw.search(q, 3, 10), expected);
  EXPECT_EQ(hnsw.search(q, 3, 10), expected);
  const auto pts = random_points(300, 8, 69);  // and on a real graph, NSW at ef >= n equals brute force
  NswIndex nsw2(8, Metric::kCosine);
  BruteForceIndex brute2(8, Metric::kCosine);
  for (std::size_t i = 0; i < pts.size(); ++i) {
    nsw2.add(i, pts[i]);
    brute2.add(i, pts[i]);
  }
  for (const auto& query : random_points(10, 8, 70)) EXPECT_EQ(nsw2.search(query, 5, 300), brute2.search(query, 5));
}

// The Day 12 lead, resolved: on the same 1,500 vectors, inner product leaves short vectors unreachable (58 with the
// heuristic); cosine (normalise first) leaves none, and finds every stored vector as its own nearest.
TEST(Cosine, FixesTheInnerProductOrphans) {
  const auto pts = random_points(1500, 12, 51);
  auto unreachable = [&](Metric metric) {
    HnswIndex index(12, metric, HnswParams{.m = 6, .ef_construction = 40});
    for (std::size_t i = 0; i < pts.size(); ++i) index.add(5000 + i, pts[i]);
    const auto report = index.check();
    EXPECT_TRUE(report.ok()) << report.summary();
    return report.unreachable_per_layer[0];
  };
  const std::size_t ip = unreachable(Metric::kInnerProduct), cos = unreachable(Metric::kCosine);
  std::cout << "[ info ] unreachable layer-0 nodes of 1,500: inner product " << ip << ", cosine " << cos << "\n";
  EXPECT_GT(ip, 0u);
  EXPECT_EQ(cos, 0u);
}

// Under raw inner product a stored vector is often NOT its own top-1 (a longer vector in its direction wins).
// Correct behaviour, so it's asserted against brute force, never "expected to find itself". Under cosine it is.
TEST(InnerProduct, AStoredVectorNeedNotBeItsOwnNearest) {
  const auto pts = random_points(300, 8, 63);
  BruteForceIndex ip(8, Metric::kInnerProduct), cos(8, Metric::kCosine);
  for (std::size_t i = 0; i < pts.size(); ++i) {
    ip.add(i, pts[i]);
    cos.add(i, pts[i]);
  }
  std::size_t not_self_ip = 0, not_self_cos = 0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    not_self_ip += ip.search(pts[i], 1)[0].id != i ? 1 : 0;
    not_self_cos += cos.search(pts[i], 1)[0].id != i ? 1 : 0;
  }
  std::cout << "[ info ] of 300 stored vectors, not their own top-1: inner product " << not_self_ip << ", cosine "
            << not_self_cos << "\n";
  EXPECT_GT(not_self_ip, 0u);
  EXPECT_EQ(not_self_cos, 0u);
}

// ---- edge cases ----

TEST(EdgeCases, EmptyIndexAndKLargerThanSize) {
  for (const Metric metric : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    BruteForceIndex brute(2, metric);
    NswIndex nsw(2, metric);
    HnswIndex hnsw(2, metric);
    const std::vector<float> q{1, 1};
    EXPECT_TRUE(brute.search(q, 5).empty());
    EXPECT_TRUE(nsw.search(q, 5, 10).empty());
    EXPECT_TRUE(hnsw.search(q, 5, 10).empty());
    for (VectorId i = 0; i < 3; ++i) {
      const std::vector<float> v{static_cast<float>(i) + 1, 1};
      brute.add(i, v);
      nsw.add(i, v);
      hnsw.add(i, v);
    }
    EXPECT_EQ(brute.search(q, 50).size(), 3u);
    EXPECT_EQ(nsw.search(q, 50, 1).size(), 3u);
    EXPECT_EQ(hnsw.search(q, 50, 1).size(), 3u);
    EXPECT_EQ(hnsw.search(q, 50, 1), brute.search(q, 50));
  }
}

// 50 distinct vectors, each stored 4 times under different ids (inserted interleaved). Every copy must be found:
// a query equal to a stored vector returns its 4 copies at distance 0, smallest ids first.
TEST(EdgeCases, DuplicateVectorsAreAllFindable) {
  const auto distinct = random_points(50, 8, 64);
  HnswIndex index(8, Metric::kL2, HnswParams{.m = 6, .ef_construction = 40});
  for (std::size_t copy = 0; copy < 4; ++copy) {
    for (std::size_t i = 0; i < distinct.size(); ++i) index.add(copy * 100 + i, distinct[i]);
  }
  const auto report = index.check();
  ASSERT_TRUE(report.ok()) << report.summary();
  EXPECT_EQ(report.unreachable_per_layer[0], 0u) << report.summary();
  for (std::size_t i = 0; i < distinct.size(); ++i) {
    const auto r = index.search(distinct[i], 4, 64);
    EXPECT_EQ(ids(r), (std::vector<VectorId>{i, 100 + i, 200 + i, 300 + i})) << "vector " << i;
    for (const auto& hit : r) EXPECT_EQ(hit.distance, 0.0f);
  }
}

// Every vector identical: every distance is 0. The graph stays valid and search still returns the smallest ids,
// but most nodes are unreachable: see the next test for why.
TEST(EdgeCases, AllIdenticalVectorsStayValid) {
  for (const auto selection : {vsearch::Selection::kHeuristic, vsearch::Selection::kSimple}) {
    HnswIndex index(4, Metric::kL2, HnswParams{.m = 4, .ef_construction = 20, .selection = selection});
    const std::vector<float> v{0.5f, -1, 2, 0};
    for (VectorId i = 0; i < 300; ++i) index.add(i, v);
    const auto report = index.check();
    ASSERT_TRUE(report.ok()) << report.summary();
    std::cout << "[ info ] 300 identical vectors ("
              << (selection == vsearch::Selection::kHeuristic ? "heuristic" : "simple") << "): " << report.summary()
              << "\n";
    EXPECT_EQ(ids(index.search(v, 5, 300)), (std::vector<VectorId>{0, 1, 2, 3, 4}));
  }
}

// Known limit, pinned (ADR 0013): a group of identical vectors at least as large as the layer-0 cap (2M) fills
// each copy's list with the other copies at distance 0, so every link leaving the group is trimmed: closed islands.
// Below the cap, all reachable. Fix when needed: store one node per distinct vector, mapping many ids to it.
// If a later change removes the islands, this test fails on purpose: update it and the ADR.
TEST(EdgeCases, DuplicateGroupsAtTheLayer0CapFormIslands) {
  auto unreachable = [](std::size_t copies) {
    HnswIndex index(4, Metric::kL2, HnswParams{.m = 4, .ef_construction = 20});  // layer-0 cap 8
    for (VectorId i = 0; i < 300; ++i) {
      const auto d = static_cast<float>(i % (300 / copies));
      index.add(i, std::vector<float>{d, d * 0.5f, 1, 0});
    }
    const auto report = index.check();
    EXPECT_TRUE(report.ok()) << report.summary();
    return report.unreachable_per_layer[0];
  };
  EXPECT_EQ(unreachable(2), 0u);
  EXPECT_EQ(unreachable(4), 0u);
  EXPECT_GT(unreachable(8), 100u);  // groups of 8 = the cap
  EXPECT_GT(unreachable(16), 100u);
}

// Search between inserts: after every insert, an exhaustive search (ef >= n) equals brute force over what has been
// inserted so far, while the entry point and layers keep changing. All three metrics.
TEST(EdgeCases, SearchBetweenInsertsIsExactAtEveryStep) {
  for (const Metric metric : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    const auto pts = random_points(200, 6, 65);
    const auto queries = random_points(200, 6, 66);
    HnswIndex index(6, metric, HnswParams{.m = 5, .ef_construction = 30});
    BruteForceIndex exact(6, metric);
    for (std::size_t i = 0; i < pts.size(); ++i) {
      index.add(i, pts[i]);
      exact.add(i, pts[i]);
      const auto report = index.check();
      ASSERT_TRUE(report.ok()) << "after insert " << i << "\n" << report.summary();
      if (report.unreachable_per_layer[0] != 0) continue;  // exactness needs reachability (inner product, rarely)
      ASSERT_EQ(index.search(queries[i], 5, 256), exact.search(queries[i], 5)) << "after insert " << i;
    }
  }
}

TEST(EdgeCases, OneDimensionalData) {
  const auto pts = random_points(500, 1, 67);
  HnswIndex index(1, Metric::kL2, HnswParams{.m = 4, .ef_construction = 40});
  BruteForceIndex exact(1, Metric::kL2);
  for (std::size_t i = 0; i < pts.size(); ++i) {
    index.add(i, pts[i]);
    exact.add(i, pts[i]);
  }
  const auto report = index.check();
  ASSERT_TRUE(report.ok()) << report.summary();
  ASSERT_EQ(report.unreachable_per_layer[0], 0u);
  for (const auto& q : random_points(30, 1, 68)) EXPECT_EQ(index.search(q, 5, 500), exact.search(q, 5));
}
