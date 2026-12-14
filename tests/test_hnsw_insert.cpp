#include <gtest/gtest.h>

#include <algorithm>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/distance.hpp"
#include "vsearch/hnsw_index.hpp"

using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::LayeredGraph;
using vsearch::Metric;
using vsearch::NodeId;

namespace {

std::set<NodeId> on(const HnswIndex& index, NodeId node, int layer) {
  const auto& l = index.graph().links(node, layer);
  return {l.begin(), l.end()};
}

// Structural invariants of a layered graph; returns the first problem or "".
std::string structure_problem(const LayeredGraph& g) {
  for (NodeId node = 0; node < g.size(); ++node) {
    for (int layer = 0; layer <= g.level(node); ++layer) {
      const auto& l = g.links(node, layer);
      const std::string where = "node " + std::to_string(node) + " layer " + std::to_string(layer);
      if (l.size() > g.degree_cap(layer)) return where + ": over its cap";
      if (std::set<NodeId>(l.begin(), l.end()).size() != l.size()) return where + ": duplicate link";
      for (const NodeId other : l) {
        if (other == node) return where + ": self-link";
        if (other >= g.size()) return where + ": link to a missing node";
        if (g.level(other) < layer) return where + ": link to a node that isn't on this layer";
      }
    }
  }
  if (g.size() > 0 && g.level(g.entry_point()) != g.max_level()) return "entry point is not on the top layer";
  return "";
}

// Nodes on `layer` that a search starting at the entry point can't reach on that layer.
std::size_t unreachable_on(const LayeredGraph& g, int layer) {
  if (g.size() == 0) return 0;
  std::vector<bool> seen(g.size(), false);
  std::queue<NodeId> todo;
  seen[g.entry_point()] = true;
  todo.push(g.entry_point());
  std::size_t reached = 1;
  while (!todo.empty()) {
    const NodeId cur = todo.front();
    todo.pop();
    for (const NodeId next : g.links(cur, layer)) {
      if (!seen[next]) {
        seen[next] = true;
        ++reached;
        todo.push(next);
      }
    }
  }
  return g.layer_size(layer) - reached;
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

// The lesson's worked example: 1-D, M = 2, upper cap 2, layer-0 cap 4, levels fixed by hand.
TEST(HnswInsert, ReproducesTheLessonExample) {
  HnswIndex index(1, Metric::kL2, HnswParams{.m = 2, .max_degree = 2, .max_degree0 = 4, .ef_construction = 100,
                                          .selection = vsearch::Selection::kSimple});
  enum : NodeId { A, B, C, D, E, F };
  const std::vector<std::pair<float, int>> inserts{{0.0f, 1}, {10.0f, 0}, {20.0f, 2}, {12.0f, 0}, {5.0f, 1}};
  for (const auto& [x, level] : inserts) index.add_with_level(index.size(), std::vector<float>{x}, level);

  EXPECT_EQ(index.graph().entry_point(), C);  // C (level 2) took over from A
  EXPECT_EQ(index.graph().max_level(), 2);
  EXPECT_EQ(on(index, A, 0), (std::set<NodeId>{B, C, E}));
  EXPECT_EQ(on(index, B, 0), (std::set<NodeId>{A, C, D, E}));
  EXPECT_EQ(on(index, C, 0), (std::set<NodeId>{A, B, D}));
  EXPECT_EQ(on(index, D, 0), (std::set<NodeId>{B, C}));
  EXPECT_EQ(on(index, E, 0), (std::set<NodeId>{A, B}));  // A and B tie at 5: both fit
  EXPECT_EQ(on(index, A, 1), (std::set<NodeId>{C, E}));
  EXPECT_EQ(on(index, C, 1), (std::set<NodeId>{A, E}));
  EXPECT_EQ(on(index, E, 1), (std::set<NodeId>{A, C}));
  EXPECT_TRUE(on(index, C, 2).empty());

  // Exercise 3: F = 8, level 1. Both layers overflow; C loses links on both.
  index.add_with_level(F, std::vector<float>{8}, 1);
  EXPECT_EQ(on(index, F, 1), (std::set<NodeId>{A, E}));
  EXPECT_EQ(on(index, E, 1), (std::set<NodeId>{A, F}));  // dropped C
  EXPECT_EQ(on(index, A, 1), (std::set<NodeId>{E, F}));  // dropped C
  EXPECT_EQ(on(index, C, 1), (std::set<NodeId>{A, E}));  // C still points out; nothing points back
  EXPECT_EQ(on(index, F, 0), (std::set<NodeId>{B, E}));
  EXPECT_EQ(on(index, B, 0), (std::set<NodeId>{A, D, E, F}));  // dropped C (tie with A at 10, larger id)
  EXPECT_EQ(on(index, E, 0), (std::set<NodeId>{A, B, F}));
  EXPECT_EQ(index.graph().entry_point(), C);  // F isn't taller
}

TEST(HnswInsert, KeepsItsStructureOnRandomData) {
  std::mt19937 rng(8);
  HnswIndex index(16, Metric::kL2, HnswParams{.m = 8, .ef_construction = 64, .seed = 1});
  for (const auto& p : random_points(2000, 16, rng)) index.add(index.size(), p);

  const auto& g = index.graph();
  EXPECT_EQ(structure_problem(g), "");
  EXPECT_EQ(g.size(), 2000u);
  EXPECT_EQ(g.layer_size(0), 2000u);
  std::cout << "[ info ] 2000 x 16, M=8: top layer " << g.max_level() << "; per layer: nodes (unreachable)";
  for (int l = 0; l <= g.max_level(); ++l) std::cout << " | " << g.layer_size(l) << " (" << unreachable_on(g, l) << ")";
  std::cout << "\n";
  EXPECT_LE(unreachable_on(g, 0), g.size() / 100);
  // Upper layers orphan more (cap M instead of 2M): 22 of 259 on layer 1 here. Reported, not yet required;
  // re-measured after the heuristic (Day 11). An orphan on layer 1 is still on layer 0, so it can be found.
}

// How good are the links? For each node: of its M closest layer-0 links, the share that are among its true M
// nearest neighbours. Measured: ~0.76 on this data even with an EXHAUSTIVE insertion search (efConstruction = n),
// because "nearest neighbour" isn't symmetric (B in A's 8-NN implies A in B's 8-NN only ~42% of the time here):
// a later B links to A only if A is among B's own M closest. So the right test isn't a fixed number but:
// a normal insertion search (efConstruction 100) loses almost nothing compared with an exhaustive one.
TEST(HnswInsert, InsertionSearchLosesAlmostNoNeighboursComparedWithExhaustive) {
  std::mt19937 rng(9);
  const std::size_t n = 2000, dim = 16, m = 8;
  const auto pts = random_points(n, dim, rng);
  vsearch::BruteForceIndex exact(dim, Metric::kL2);
  for (std::size_t i = 0; i < n; ++i) exact.add(i, pts[i]);
  std::vector<std::set<NodeId>> truth(n);
  for (NodeId node = 0; node < n; ++node) {
    for (const auto& hit : exact.search(pts[node], m + 1)) {
      if (hit.id != node) truth[node].insert(static_cast<NodeId>(hit.id));
    }
  }
  auto link_quality = [&](std::size_t ef_construction) {
    HnswIndex index(dim, Metric::kL2, HnswParams{.m = m, .ef_construction = ef_construction, .seed = 2,
                                           .selection = vsearch::Selection::kSimple});
    for (std::size_t i = 0; i < n; ++i) index.add(i, pts[i]);
    double total = 0;
    for (NodeId node = 0; node < n; ++node) {
      std::vector<vsearch::SearchResult> links;
      for (const NodeId other : index.graph().links(node, 0)) {
        links.push_back({other, vsearch::l2_squared(pts[node], pts[other])});
      }
      std::sort(links.begin(), links.end(), vsearch::closer);
      links.resize(std::min(links.size(), m));
      std::size_t good = 0;
      for (const auto& l : links) good += truth[node].contains(static_cast<NodeId>(l.id)) ? 1 : 0;
      total += static_cast<double>(good) / static_cast<double>(m);
    }
    return total / static_cast<double>(n);
  };
  const double normal = link_quality(100), exhaustive = link_quality(n);
  std::cout << "[ info ] layer-0 link quality: efConstruction 100 -> " << normal << ", exhaustive (" << n
            << ") -> " << exhaustive << "\n";
  EXPECT_GE(normal, exhaustive - 0.02);
  EXPECT_GE(exhaustive, 0.7);  // sanity: well above what random links would give (~0.004)
}

TEST(HnswInsert, SameSeedSameGraphDifferentSeedDifferentGraph) {
  std::mt19937 rng(10);
  const auto pts = random_points(500, 8, rng);
  auto build = [&](std::uint64_t seed) {
    HnswIndex index(8, Metric::kL2, HnswParams{.m = 6, .ef_construction = 40, .seed = seed});
    for (std::size_t i = 0; i < pts.size(); ++i) index.add(i, pts[i]);
    return index;
  };
  const HnswIndex a = build(5), b = build(5), c = build(6);
  bool any_difference = false;
  for (NodeId node = 0; node < pts.size(); ++node) {
    ASSERT_EQ(a.graph().level(node), b.graph().level(node));
    for (int l = 0; l <= a.graph().level(node); ++l) ASSERT_EQ(a.graph().links(node, l), b.graph().links(node, l));
    if (a.graph().level(node) != c.graph().level(node)) any_difference = true;
  }
  EXPECT_TRUE(any_difference);
}

TEST(HnswInsert, RejectsBadInputAndParameters) {
  EXPECT_THROW(HnswIndex(0, Metric::kL2), std::invalid_argument);
  EXPECT_THROW(HnswIndex(2, Metric::kL2, HnswParams{.m = 1}), std::invalid_argument);
  EXPECT_THROW(HnswIndex(2, Metric::kL2, HnswParams{.m = 4, .max_degree = 3}), std::invalid_argument);
  EXPECT_THROW(HnswIndex(2, Metric::kL2, HnswParams{.m = 4, .max_degree0 = 3}), std::invalid_argument);
  EXPECT_THROW(HnswIndex(2, Metric::kL2, HnswParams{.ef_construction = 0}), std::invalid_argument);

  HnswIndex index(2, Metric::kL2);
  index.add(1, std::vector<float>{0, 0});
  EXPECT_THROW(index.add(1, std::vector<float>{1, 1}), std::invalid_argument);
  EXPECT_THROW(index.add(2, std::vector<float>{1}), std::invalid_argument);
  EXPECT_THROW(index.add(2, std::vector<float>{std::numeric_limits<float>::infinity(), 0}), std::invalid_argument);
  EXPECT_THROW(index.add_with_level(2, std::vector<float>{1, 1}, -1), std::invalid_argument);
  EXPECT_EQ(index.size(), 1u);
  EXPECT_EQ(index.graph().size(), 1u);  // a rejected add leaves no half-added node behind
}
