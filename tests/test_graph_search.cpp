#include "vsearch/graph_search.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/distance.hpp"
#include "vsearch/recall.hpp"

using vsearch::NodeId;
using vsearch::SearchResult;

namespace {

// A small graph for tests: points plus undirected links.
struct TestGraph {
  std::vector<std::vector<float>> points;
  std::vector<std::vector<NodeId>> links;

  void link(NodeId a, NodeId b) {
    links[a].push_back(b);
    links[b].push_back(a);
  }

  std::vector<SearchResult> search(const std::vector<float>& query, std::vector<NodeId> entry, std::size_t ef,
                                   std::size_t* distance_calls = nullptr) const {
    return vsearch::search_layer(
        entry, ef, [&](NodeId n) -> const std::vector<NodeId>& { return links[n]; },
        [&](NodeId n) {
          if (distance_calls) ++*distance_calls;
          return vsearch::l2_squared(query, points[n]);
        });
  }
};

std::vector<vsearch::VectorId> ids_of(const std::vector<SearchResult>& r) {
  std::vector<vsearch::VectorId> ids;
  for (const auto& x : r) ids.push_back(x.id);
  return ids;
}

// The lesson's trap: from A, greedy prefers B (a dead end) over D, the way to the true nearest T.
//   A (0,0) -- B (4,4)                                  B is a dead end
//   A (0,0) -- D (2,-1) -- E (5,-1) -- T (9,0)          query (10, 0)
enum : NodeId { A, B, D, E, T };
TestGraph trap() {
  TestGraph g{{{0, 0}, {4, 4}, {2, -1}, {5, -1}, {9, 0}}, std::vector<std::vector<NodeId>>(5)};
  g.link(A, B);
  g.link(A, D);
  g.link(D, E);
  g.link(E, T);
  return g;
}

// n random points, each linked to its `degree` nearest (plus the reverse links), and a chain through all
// nodes so the graph is surely connected.
TestGraph random_knn_graph(std::size_t n, std::size_t dim, std::size_t degree, std::mt19937& rng) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  TestGraph g{std::vector<std::vector<float>>(n, std::vector<float>(dim)), std::vector<std::vector<NodeId>>(n)};
  vsearch::BruteForceIndex exact(dim, vsearch::Metric::kL2);
  for (std::size_t i = 0; i < n; ++i) {
    for (auto& x : g.points[i]) x = normal(rng);
    exact.add(i, g.points[i]);
  }
  for (std::size_t i = 0; i < n; ++i) {
    for (const auto& hit : exact.search(g.points[i], degree + 1)) {  // +1: the node itself comes first
      if (hit.id != i) g.links[i].push_back(static_cast<NodeId>(hit.id));
    }
    if (i + 1 < n) g.links[i].push_back(static_cast<NodeId>(i + 1));
  }
  for (std::size_t i = 0; i < n; ++i) {  // add reverse links, no duplicates
    for (const NodeId j : std::vector<NodeId>(g.links[i])) {
      auto& back = g.links[j];
      if (std::find(back.begin(), back.end(), static_cast<NodeId>(i)) == back.end()) {
        back.push_back(static_cast<NodeId>(i));
      }
    }
  }
  return g;
}

}  // namespace

TEST(SearchLayer, GreedyWithEf1GetsStuckInTheTrap) {
  const auto g = trap();
  const auto r = g.search({10, 0}, {A}, 1);
  EXPECT_EQ(ids_of(r), (std::vector<vsearch::VectorId>{B}));  // local minimum, as in the lesson
}

TEST(SearchLayer, Ef2EscapesTheTrap) {
  const auto g = trap();
  const auto r = g.search({10, 0}, {A}, 2);
  EXPECT_EQ(ids_of(r), (std::vector<vsearch::VectorId>{T, E}));  // the lesson's trace
  EXPECT_FLOAT_EQ(r[0].distance, 1.0f);
  EXPECT_FLOAT_EQ(r[1].distance, 26.0f);
}

TEST(SearchLayer, WalksAChainToTheFarEnd) {
  TestGraph g{{}, std::vector<std::vector<NodeId>>(10)};
  for (int i = 0; i < 10; ++i) g.points.push_back({static_cast<float>(i)});
  for (NodeId i = 0; i + 1 < 10; ++i) g.link(i, i + 1);
  EXPECT_EQ(ids_of(g.search({9.2f}, {0}, 1)), (std::vector<vsearch::VectorId>{9}));
}

TEST(SearchLayer, ResultsAreSortedAndAtMostEf) {
  const auto g = trap();
  const auto r = g.search({10, 0}, {A}, 3);
  ASSERT_EQ(r.size(), 3u);
  EXPECT_TRUE(std::is_sorted(r.begin(), r.end(), vsearch::closer));
  EXPECT_EQ(g.search({10, 0}, {A}, 100).size(), 5u);  // ef larger than the graph: everything reachable
}

TEST(SearchLayer, NoNodeIsMeasuredTwice) {
  std::mt19937 rng(7);
  const auto g = random_knn_graph(300, 8, 6, rng);
  std::size_t calls = 0;
  g.search(g.points[0], {0, 5, 5, 9}, 300, &calls);  // repeated entry point too
  EXPECT_LE(calls, 300u);
}

// The point of a graph index: a narrow beam examines a small part of the graph, not all of it.
TEST(SearchLayer, ANarrowBeamStopsEarly) {
  std::mt19937 rng(11);
  const std::size_t n = 2000;
  const auto g = random_knn_graph(n, 16, 8, rng);
  std::size_t calls = 0;
  g.search(g.points[1234], {0}, 10, &calls);
  std::cout << "[ info ] ef=10 on " << n << " nodes: " << calls << " distance calls\n";
  EXPECT_LT(calls, n / 4);
}

TEST(SearchLayer, SeveralEntryPointsAndNone) {
  const auto g = trap();
  EXPECT_EQ(g.search({10, 0}, {B, T}, 1)[0].id, T);  // T as an entry point: found at once
  EXPECT_TRUE(g.search({10, 0}, {}, 5).empty());
  EXPECT_THROW(g.search({10, 0}, {A}, 0), std::invalid_argument);
}

// With ef >= n on a connected graph the stopping rule can never fire early: the search is exhaustive,
// so it must give exactly the brute-force answer.
TEST(SearchLayer, EfAtLeastNIsExactOnAConnectedGraph) {
  std::mt19937 rng(42);
  const std::size_t n = 500, dim = 16;
  const auto g = random_knn_graph(n, dim, 4, rng);
  vsearch::BruteForceIndex exact(dim, vsearch::Metric::kL2);
  for (std::size_t i = 0; i < n; ++i) exact.add(i, g.points[i]);

  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (int q = 0; q < 20; ++q) {
    std::vector<float> query(dim);
    for (auto& x : query) x = normal(rng);
    const auto all = g.search(query, {0}, n);
    ASSERT_EQ(all.size(), n);
    const std::vector<SearchResult> top10(all.begin(), all.begin() + 10);
    EXPECT_EQ(top10, exact.search(query, 10)) << "query " << q;
  }
}

// On a navigable graph, a wider beam finds more of the true neighbours (on average over queries).
TEST(SearchLayer, RecallGrowsWithEf) {
  std::mt19937 rng(3);
  const std::size_t n = 2000, dim = 16, k = 10, queries = 100;
  const auto g = random_knn_graph(n, dim, 8, rng);
  vsearch::BruteForceIndex exact(dim, vsearch::Metric::kL2);
  for (std::size_t i = 0; i < n; ++i) exact.add(i, g.points[i]);

  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<std::vector<float>> qs(queries, std::vector<float>(dim));
  vsearch::IntMatrix truth{queries, k, {}};
  for (auto& query : qs) {
    for (auto& x : query) x = normal(rng);
    for (const auto& hit : exact.search(query, k)) truth.values.push_back(static_cast<std::int32_t>(hit.id));
  }

  double previous = 0.0;
  for (const std::size_t ef : {10u, 20u, 40u, 80u, 160u}) {
    std::vector<std::vector<SearchResult>> results;
    for (const auto& query : qs) {
      auto r = g.search(query, {0}, ef);
      r.resize(std::min(r.size(), k));
      results.push_back(r);
    }
    const double recall = vsearch::mean_recall_at_k(results, truth, k);
    std::cout << "[ info ] ef=" << ef << " recall@10=" << recall << "\n";
    EXPECT_GE(recall, previous) << "ef=" << ef;
    previous = recall;
  }
  EXPECT_GE(previous, 0.95);  // a kNN graph with a wide beam should find nearly everything
}
