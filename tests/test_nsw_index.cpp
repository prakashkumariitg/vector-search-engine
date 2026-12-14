#include "vsearch/nsw_index.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/recall.hpp"

using vsearch::Metric;
using vsearch::NodeId;
using vsearch::NswIndex;
using vsearch::NswParams;

namespace {

std::set<NodeId> link_set(const NswIndex& index, NodeId n) {
  const auto& l = index.links(n);
  return {l.begin(), l.end()};
}

// Structural invariants that must always hold. Returns the first problem, or "" if none.
std::string structure_problem(const NswIndex& index) {
  const std::size_t n = index.size();
  for (NodeId node = 0; node < n; ++node) {
    const auto& l = index.links(node);
    if (l.size() > index.params().max_degree) return "node " + std::to_string(node) + " over max_degree";
    if (std::set<NodeId>(l.begin(), l.end()).size() != l.size()) return "duplicate link at " + std::to_string(node);
    for (const NodeId other : l) {
      if (other == node) return "self-link at " + std::to_string(node);
      if (other >= n) return "link to a missing node at " + std::to_string(node);
    }
  }
  return "";
}

// Which nodes a search from the entry point can ever reach (BFS over the directed links).
// Not guaranteed to be all of them: shrinking can remove every link that points to a node.
std::vector<bool> reachable(const NswIndex& index) {
  std::vector<bool> seen(index.size(), false);
  if (index.size() == 0) return seen;
  std::queue<NodeId> todo;
  seen[NswIndex::kEntryPoint] = true;
  todo.push(NswIndex::kEntryPoint);
  while (!todo.empty()) {
    const NodeId cur = todo.front();
    todo.pop();
    for (const NodeId next : index.links(cur)) {
      if (!seen[next]) {
        seen[next] = true;
        todo.push(next);
      }
    }
  }
  return seen;
}

std::size_t count_unreachable(const NswIndex& index) {
  const auto seen = reachable(index);
  return static_cast<std::size_t>(std::count(seen.begin(), seen.end(), false));
}

std::vector<std::vector<float>> random_points(std::size_t n, std::size_t dim, std::mt19937& rng) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<std::vector<float>> pts(n, std::vector<float>(dim));
  for (auto& p : pts) {
    for (auto& x : p) x = normal(rng);
  }
  return pts;
}

}  // namespace

// The lesson's worked example: 1-D, M = 2, max_degree = 3. A=0, B=100, C=50, D=10, E=60, then F=55.
TEST(NswIndex, ReproducesTheLessonExample) {
  NswIndex index(1, Metric::kL2, NswParams{.m = 2, .max_degree = 3, .ef_construction = 100});
  enum : NodeId { A, B, C, D, E, F };
  for (const float x : {0.0f, 100.0f, 50.0f, 10.0f, 60.0f}) index.add(index.size(), std::vector<float>{x});

  EXPECT_EQ(link_set(index, A), (std::set<NodeId>{B, C, D}));
  EXPECT_EQ(link_set(index, B), (std::set<NodeId>{A, C, E}));  // B still links to C ...
  EXPECT_EQ(link_set(index, C), (std::set<NodeId>{A, D, E}));  // ... but C dropped B (tie with A, larger id)
  EXPECT_EQ(link_set(index, D), (std::set<NodeId>{A, C}));
  EXPECT_EQ(link_set(index, E), (std::set<NodeId>{B, C}));

  index.add(F, std::vector<float>{55.0f});  // exercise 3: links C and E; C overflows and drops A
  EXPECT_EQ(link_set(index, F), (std::set<NodeId>{C, E}));
  EXPECT_EQ(link_set(index, C), (std::set<NodeId>{D, E, F}));
  EXPECT_EQ(link_set(index, E), (std::set<NodeId>{B, C, F}));
}

TEST(NswIndex, KeepsItsStructuralInvariantsOnRandomData) {
  std::mt19937 rng(1);
  NswIndex index(16, Metric::kL2, NswParams{.m = 8, .ef_construction = 64});
  for (const auto& p : random_points(2000, 16, rng)) index.add(index.size(), p);
  EXPECT_EQ(structure_problem(index), "");
}

// Simple shrinking can orphan a node: it keeps its own links, but every node that linked to it later dropped
// it. Measured on this data (2,000 x 16, M = 8): L2 orphans 2 with max_degree 2M and 0 with 4M; inner product
// orphans 61 with 2M. The test pins down that orphans exist, have no incoming links, and are rare for L2.
TEST(NswIndex, OrphanedNodesAreRareForL2AndHaveNoIncomingLinks) {
  std::mt19937 rng(1);
  NswIndex index(16, Metric::kL2, NswParams{.m = 8, .ef_construction = 64});
  for (const auto& p : random_points(2000, 16, rng)) index.add(index.size(), p);

  const auto seen = reachable(index);
  std::vector<int> incoming(index.size(), 0);
  for (NodeId a = 0; a < index.size(); ++a) {
    for (const NodeId b : index.links(a)) ++incoming[b];
  }
  std::size_t orphans = 0;
  for (NodeId a = 0; a < index.size(); ++a) {
    if (!seen[a]) {
      ++orphans;
      EXPECT_EQ(incoming[a], 0) << "node " << a;
      EXPECT_EQ(index.links(a).size(), 8u) << "node " << a << " still has its own links";
    }
  }
  std::cout << "[ info ] orphaned nodes: " << orphans << " of " << index.size() << "\n";
  EXPECT_LE(orphans, index.size() / 100);
}

TEST(NswIndex, RecallAgainstBruteForceRisesWithEf) {
  std::mt19937 rng(2);
  const std::size_t n = 3000, dim = 16, k = 10;
  const auto pts = random_points(n, dim, rng);
  NswIndex index(dim, Metric::kL2, NswParams{.m = 12, .ef_construction = 100});
  vsearch::BruteForceIndex exact(dim, Metric::kL2);
  for (std::size_t i = 0; i < n; ++i) {
    index.add(i, pts[i]);
    exact.add(i, pts[i]);
  }
  const auto queries = random_points(100, dim, rng);
  vsearch::IntMatrix truth{queries.size(), k, {}};
  for (const auto& q : queries) {
    for (const auto& hit : exact.search(q, k)) truth.values.push_back(static_cast<std::int32_t>(hit.id));
  }
  double previous = 0.0;
  for (const std::size_t ef : {10u, 40u, 160u}) {
    std::vector<std::vector<vsearch::SearchResult>> results;
    for (const auto& q : queries) results.push_back(index.search(q, k, ef));
    const double recall = vsearch::mean_recall_at_k(results, truth, k);
    std::cout << "[ info ] random 3000 x 16, M=12: ef=" << ef << " recall@10=" << recall << "\n";
    EXPECT_GE(recall, previous);
    previous = recall;
  }
  EXPECT_GE(previous, 0.95);
}

TEST(NswIndex, EfAtLeastNIsExactOverReachableNodesBothMetrics) {
  std::mt19937 rng(3);
  for (const Metric metric : {Metric::kL2, Metric::kInnerProduct}) {
    const auto pts = random_points(300, 8, rng);
    NswIndex index(8, metric, NswParams{.m = 6, .ef_construction = 50});
    for (std::size_t i = 0; i < pts.size(); ++i) index.add(i, pts[i]);
    ASSERT_EQ(structure_problem(index), "");
    // ef >= n makes the search exhaustive over what it can reach, so it must equal brute force over exactly
    // the reachable nodes (inner product orphans a few nodes; they can never be returned).
    const auto seen = reachable(index);
    vsearch::BruteForceIndex exact_reachable(8, metric);
    for (std::size_t i = 0; i < pts.size(); ++i) {
      if (seen[i]) exact_reachable.add(i, pts[i]);
    }
    std::cout << "[ info ] " << (metric == Metric::kL2 ? "L2" : "IP") << ": "
              << count_unreachable(index) << " of 300 unreachable\n";
    for (const auto& q : random_points(10, 8, rng)) EXPECT_EQ(index.search(q, 5, 300), exact_reachable.search(q, 5));
  }
}

TEST(NswIndex, SameInsertsGiveTheSameGraph) {
  std::mt19937 rng(4);
  const auto pts = random_points(500, 8, rng);
  NswIndex a(8, Metric::kL2, NswParams{.m = 6, .ef_construction = 40});
  NswIndex b(8, Metric::kL2, NswParams{.m = 6, .ef_construction = 40});
  for (std::size_t i = 0; i < pts.size(); ++i) {
    a.add(i, pts[i]);
    b.add(i, pts[i]);
  }
  for (NodeId node = 0; node < pts.size(); ++node) ASSERT_EQ(a.links(node), b.links(node));
}

TEST(NswIndex, SmallAndEmptyIndexes) {
  NswIndex index(2, Metric::kL2, NswParams{.m = 2});
  EXPECT_TRUE(index.search(std::vector<float>{0, 0}, 3, 10).empty());
  index.add(42, std::vector<float>{1, 1});
  const auto one = index.search(std::vector<float>{0, 0}, 3, 10);
  ASSERT_EQ(one.size(), 1u);
  EXPECT_EQ(one[0].id, 42u);  // user ids come back, not node numbers
  index.add(7, std::vector<float>{0, 0});
  EXPECT_EQ(index.search(std::vector<float>{0, 0}, 1, 1)[0].id, 7u);
  EXPECT_TRUE(index.search(std::vector<float>{0, 0}, 0, 10).empty());
}

TEST(NswIndex, RejectsBadInputAndParameters) {
  EXPECT_THROW(NswIndex(0, Metric::kL2), std::invalid_argument);
  EXPECT_THROW(NswIndex(2, Metric::kL2, NswParams{.m = 0}), std::invalid_argument);
  EXPECT_THROW(NswIndex(2, Metric::kL2, NswParams{.m = 4, .max_degree = 3}), std::invalid_argument);
  EXPECT_THROW(NswIndex(2, Metric::kL2, NswParams{.ef_construction = 0}), std::invalid_argument);

  NswIndex index(2, Metric::kL2);
  index.add(1, std::vector<float>{0, 0});
  EXPECT_THROW(index.add(1, std::vector<float>{1, 1}), std::invalid_argument);  // duplicate id
  EXPECT_THROW(index.add(2, std::vector<float>{1}), std::invalid_argument);
  EXPECT_THROW(index.add(2, std::vector<float>{std::numeric_limits<float>::quiet_NaN(), 1}),
               std::invalid_argument);
  EXPECT_THROW(index.search(std::vector<float>{1}, 1, 1), std::invalid_argument);
  EXPECT_EQ(index.size(), 1u);
}
