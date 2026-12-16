#include <gtest/gtest.h>

#include <algorithm>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/recall.hpp"

using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::Metric;
using vsearch::SearchResult;
using vsearch::VectorId;

namespace {

std::vector<std::vector<float>> random_points(std::size_t n, std::size_t dim, std::mt19937& rng) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<std::vector<float>> pts(n, std::vector<float>(dim));
  for (auto& p : pts) {
    for (auto& x : p) x = normal(rng);
  }
  return pts;
}

std::vector<VectorId> ids_of(const std::vector<SearchResult>& r) {
  std::vector<VectorId> ids;
  for (const auto& x : r) ids.push_back(x.id);
  return ids;
}

// Day 8's worked example graph (A..F), built with fixed levels.
HnswIndex lesson_graph() {
  HnswIndex index(1, Metric::kL2, HnswParams{.m = 2, .max_degree = 2, .max_degree0 = 4, .ef_construction = 100,
                                          .selection = vsearch::Selection::kSimple});
  const std::vector<std::pair<float, int>> inserts{{0.0f, 1}, {10.0f, 0}, {20.0f, 2},
                                                   {12.0f, 0}, {5.0f, 1},  {8.0f, 1}};
  for (const auto& [x, level] : inserts) index.add_with_level(index.size(), std::vector<float>{x}, level);
  return index;
}

}  // namespace

// The lesson's trace: query 11, k = 2, efSearch = 2: descent C -> E -> F, then the beam finds B and D.
TEST(HnswSearch, ReproducesTheLessonTrace) {
  const HnswIndex index = lesson_graph();
  enum : VectorId { A, B, C, D, E, F };
  const auto r = index.search(std::vector<float>{11}, 2, 2);
  EXPECT_EQ(ids_of(r), (std::vector<VectorId>{B, D}));
  EXPECT_FLOAT_EQ(r[0].distance, 1.0f);
  EXPECT_FLOAT_EQ(r[1].distance, 1.0f);
  EXPECT_EQ(ids_of(index.search(std::vector<float>{11}, 1, 1)), (std::vector<VectorId>{B}));  // exercise 1
}

// efSearch >= n makes layer 0 exhaustive over what it can reach, so the answer must equal brute force over the
// *reachable* nodes, for both metrics. With L2 every node is reachable here; inner product left 2 of 400
// unreachable (found by the invariant checker on Day 12: the test had passed by luck because those two were never
// in a top 10). So brute force is built over the nodes a walk from the entry point reaches on layer 0.
TEST(HnswSearch, EfAtLeastNEqualsBruteForceOverReachableNodes) {
  std::mt19937 rng(21);
  for (const Metric metric : {Metric::kL2, Metric::kInnerProduct}) {
    const auto pts = random_points(400, 8, rng);
    HnswIndex index(8, metric, HnswParams{.m = 8, .ef_construction = 60, .seed = 3});
    for (std::size_t i = 0; i < pts.size(); ++i) index.add(i, pts[i]);
    const auto report = index.check();
    ASSERT_TRUE(report.ok()) << report.summary();
    if (metric == Metric::kL2) {
      ASSERT_EQ(report.unreachable_per_layer[0], 0u) << report.summary();
    }

    const auto& g = index.graph();
    std::vector<bool> seen(g.size(), false);
    std::vector<vsearch::NodeId> todo{g.entry_point()};
    seen[g.entry_point()] = true;
    while (!todo.empty()) {
      const auto cur = todo.back();
      todo.pop_back();
      for (const auto next : g.links(cur, 0)) {
        if (!seen[next]) {
          seen[next] = true;
          todo.push_back(next);
        }
      }
    }
    vsearch::BruteForceIndex exact(8, metric);
    std::size_t reachable = 0;
    for (vsearch::NodeId node = 0; node < g.size(); ++node) {
      if (seen[node]) {
        exact.add(index.id_of(node), pts[index.id_of(node)]);
        ++reachable;
      }
    }
    EXPECT_EQ(g.size() - reachable, report.unreachable_per_layer[0]);  // the checker's count agrees
    for (const auto& q : random_points(20, 8, rng)) EXPECT_EQ(index.search(q, 10, 400), exact.search(q, 10));
  }
}

TEST(HnswSearch, RecallRisesWithEfAndWorkIsFarBelowBruteForce) {
  std::mt19937 rng(22);
  const std::size_t n = 5000, dim = 16, k = 10;
  const auto pts = random_points(n, dim, rng);
  HnswIndex index(dim, Metric::kL2, HnswParams{.m = 12, .ef_construction = 100, .seed = 4});
  vsearch::BruteForceIndex exact(dim, Metric::kL2);
  for (std::size_t i = 0; i < n; ++i) {
    index.add(i, pts[i]);
    exact.add(i, pts[i]);
  }
  ASSERT_TRUE(index.check().ok()) << index.check().summary();
  const auto queries = random_points(100, dim, rng);
  vsearch::IntMatrix truth{queries.size(), k, {}};
  for (const auto& q : queries) {
    for (const auto& hit : exact.search(q, k)) truth.values.push_back(static_cast<std::int32_t>(hit.id));
  }
  double previous = 0.0;
  for (const std::size_t ef : {10u, 40u, 160u}) {
    std::vector<std::vector<SearchResult>> results;
    std::size_t work = 0;
    for (const auto& q : queries) {
      vsearch::SearchStats stats;
      results.push_back(index.search(q, k, ef, &stats));
      work += stats.distance_computations;
    }
    const double recall = vsearch::mean_recall_at_k(results, truth, k);
    const double per_query = static_cast<double>(work) / static_cast<double>(queries.size());
    std::cout << "[ info ] 5000 x 16, M=12: ef=" << ef << " recall@10=" << recall << " distances/query=" << per_query
              << " (brute force: " << n << ")\n";
    EXPECT_GE(recall, previous);
    EXPECT_LT(per_query, static_cast<double>(n) / 2);
    previous = recall;
  }
  EXPECT_GE(previous, 0.95);
}

TEST(HnswSearch, ResultsAreSortedSizedAndUseUserIds) {
  std::mt19937 rng(23);
  HnswIndex index(4, Metric::kL2, HnswParams{.m = 4, .ef_construction = 20});
  const auto pts = random_points(50, 4, rng);
  for (std::size_t i = 0; i < pts.size(); ++i) index.add(1000 + i, pts[i]);  // user ids != node numbers
  const auto r = index.search(pts[7], 5, 50);  // wide beam: exhaustive here
  ASSERT_EQ(r.size(), 5u);
  EXPECT_TRUE(std::is_sorted(r.begin(), r.end(), [](const SearchResult& a, const SearchResult& b) {
    return a.distance < b.distance;
  }));
  EXPECT_EQ(r[0].id, 1007u);  // a stored vector finds itself first
  EXPECT_FLOAT_EQ(r[0].distance, 0.0f);
  EXPECT_EQ(index.search(pts[0], 100, 100).size(), 50u);  // k > n: everything
  EXPECT_EQ(index.search(pts[0], 10, 2).size(), 10u);     // ef < k: the beam is widened to k
}

// Approximate search can miss even an exact copy of a stored vector when the beam is narrow: greedy stops in a
// local minimum first. Measured on this tiny graph, simple selection: 41 / 47 / 50 of 50 stored vectors find
// themselves at ef 1 / 5 / 10. The heuristic's diverse links fix it: 50 of 50 even at ef 1 (Day 11).
TEST(HnswSearch, StoredVectorsFindThemselvesOnceTheBeamIsWideEnough) {
  std::mt19937 rng(23);
  const auto pts = random_points(50, 4, rng);
  auto self_found = [&](vsearch::Selection selection, std::size_t ef) {
    HnswIndex index(4, Metric::kL2, HnswParams{.m = 4, .ef_construction = 20, .selection = selection});
    for (std::size_t i = 0; i < pts.size(); ++i) index.add(1000 + i, pts[i]);
    std::size_t found = 0;
    for (std::size_t i = 0; i < pts.size(); ++i) found += index.search(pts[i], 1, ef)[0].id == 1000 + i ? 1 : 0;
    return found;
  };
  using vsearch::Selection;
  EXPECT_LT(self_found(Selection::kSimple, 1), 50u);  // greedy gets stuck with the m closest as links
  EXPECT_EQ(self_found(Selection::kSimple, 10), 50u);
  EXPECT_GE(self_found(Selection::kHeuristic, 1), self_found(Selection::kSimple, 1));
  EXPECT_EQ(self_found(Selection::kHeuristic, 10), 50u);
}

TEST(HnswSearch, EmptySingleAndBadQueries) {
  HnswIndex index(2, Metric::kL2, HnswParams{.m = 4});
  EXPECT_TRUE(index.search(std::vector<float>{0, 0}, 3, 10).empty());
  index.add(9, std::vector<float>{1, 1});
  const auto one = index.search(std::vector<float>{0, 0}, 3, 10);
  ASSERT_EQ(one.size(), 1u);
  EXPECT_EQ(one[0].id, 9u);
  EXPECT_TRUE(index.search(std::vector<float>{0, 0}, 0, 10).empty());
  EXPECT_EQ(index.search(std::vector<float>{0, 0}, 1, 0).size(), 1u);  // ef 0 is raised to k
  EXPECT_THROW(index.search(std::vector<float>{0}, 1, 1), std::invalid_argument);
  EXPECT_THROW(index.search(std::vector<float>{std::numeric_limits<float>::quiet_NaN(), 0}, 1, 1),
               std::invalid_argument);
}

TEST(HnswSearch, StatsCountDistanceComputations) {
  const HnswIndex index = lesson_graph();
  vsearch::SearchStats stats;
  index.search(std::vector<float>{11}, 2, 2, &stats);
  // Lesson trace: layer 2 {C}; layer 1 {C, A, E, F}; layer 0 {F, B, E, A, D, C}: each search_layer call measures
  // its own nodes (visited sets are per layer), so 1 + 4 + 6 = 11.
  EXPECT_EQ(stats.distance_computations, 11u);
}
