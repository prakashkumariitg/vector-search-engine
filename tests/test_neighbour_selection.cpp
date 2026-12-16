#include <gtest/gtest.h>

#include <cmath>
#include <queue>
#include <random>
#include <set>
#include <vector>

#include "vsearch/distance.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/neighbour_selection.hpp"

using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::Metric;
using vsearch::NodeId;
using vsearch::SearchResult;
using vsearch::Selection;
using vsearch::VectorId;

namespace {

// Candidates given as points; ids are indexes into `pts`, distances measured from q.
struct Scene {
  std::vector<std::vector<float>> pts;
  std::vector<float> q;
  std::vector<SearchResult> candidates() const {
    std::vector<SearchResult> c;
    for (std::size_t i = 0; i < pts.size(); ++i) c.push_back({i, vsearch::l2_squared(q, pts[i])});
    return c;
  }
  float between(VectorId a, VectorId b) const { return vsearch::l2_squared(pts[a], pts[b]); }
};

std::vector<VectorId> ids(const std::vector<SearchResult>& r) {
  std::vector<VectorId> out;
  for (const auto& x : r) out.push_back(x.id);
  return out;
}

}  // namespace

// The lesson's example: q = (1, 0) at the edge of a left cluster {a, b, c}, r = (4, 0) in a right cluster. M = 2.
TEST(NeighbourSelection, HeuristicKeepsTheLinkToTheOtherCluster) {
  const Scene s{{{0, 0}, {0, 1}, {-1, 0}, {4, 0}}, {1, 0}};  // a, b, c, r
  const auto c = s.candidates();
  EXPECT_EQ(ids(vsearch::select_closest(c, 2)), (std::vector<VectorId>{0, 1}));  // a, b: both on the left
  auto between = [&](VectorId a, VectorId b) { return s.between(a, b); };
  EXPECT_EQ(ids(vsearch::select_heuristic(c, 2, between)), (std::vector<VectorId>{0, 3}));  // a, r
}

// Lesson exercise 1 (1-D): q = 0, candidates 1, 2, 3, -5, M = 2 -> simple {1, 2}, heuristic {1, -5}.
TEST(NeighbourSelection, OneDimensionalExercise) {
  const Scene s{{{1}, {2}, {3}, {-5}}, {0}};
  auto between = [&](VectorId a, VectorId b) { return s.between(a, b); };
  EXPECT_EQ(ids(vsearch::select_closest(s.candidates(), 2)), (std::vector<VectorId>{0, 1}));
  EXPECT_EQ(ids(vsearch::select_heuristic(s.candidates(), 2, between)), (std::vector<VectorId>{0, 3}));
  // All on one side: only the closest survives; keep_pruned fills back up to m with the closest skipped ones.
  const Scene line{{{1}, {2}, {3}, {4}}, {0}};
  auto between_line = [&](VectorId a, VectorId b) { return line.between(a, b); };
  EXPECT_EQ(ids(vsearch::select_heuristic(line.candidates(), 3, between_line)), (std::vector<VectorId>{0}));
  EXPECT_EQ(ids(vsearch::select_heuristic(line.candidates(), 3, between_line, true)),
            (std::vector<VectorId>{0, 1, 2}));
}

// An exact tie: e = (0.5, 1) is exactly as far from the kept r = (1, 0) as from q = (0, 0) (both 1.25, exact in
// float). The rule skips e only if r is strictly closer, so a tie keeps it, as hnswlib does. Ties are real on SIFT
// (whole-number distances), so the convention changes graphs; random-data tests almost never produce one.
TEST(NeighbourSelection, AnExactTieKeepsTheCandidate) {
  const Scene s{{{1, 0}, {0.5f, 1}}, {0, 0}};  // r (1), e (1.25)
  auto between = [&](VectorId a, VectorId b) { return s.between(a, b); };
  ASSERT_EQ(s.between(0, 1), 1.25f);
  EXPECT_EQ(ids(vsearch::select_heuristic(s.candidates(), 2, between)), (std::vector<VectorId>{0, 1}));
}

// On random candidates: at most m kept, the closest always kept, every kept pair obeys the rule, every skipped
// candidate (before the limit was reached) is covered by a kept one, results sorted.
TEST(NeighbourSelection, HeuristicObeysItsRuleOnRandomData) {
  std::mt19937 rng(41);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (int trial = 0; trial < 200; ++trial) {
    Scene s;
    s.q = {normal(rng), normal(rng), normal(rng)};
    for (int i = 0; i < 30; ++i) s.pts.push_back({normal(rng), normal(rng), normal(rng)});
    auto between = [&](VectorId a, VectorId b) { return s.between(a, b); };
    const std::size_t m = 1 + static_cast<std::size_t>(trial % 8);
    const auto c = s.candidates();
    const auto kept = vsearch::select_heuristic(c, m, between);
    ASSERT_FALSE(kept.empty());
    ASSERT_LE(kept.size(), m);
    EXPECT_EQ(kept.front().id, vsearch::select_closest(c, 1).front().id);
    for (std::size_t i = 1; i < kept.size(); ++i) {
      EXPECT_TRUE(vsearch::closer(kept[i - 1], kept[i]));
      for (std::size_t j = 0; j < i; ++j) EXPECT_GE(between(kept[i].id, kept[j].id), kept[i].distance);
    }
    if (kept.size() < m) {  // nothing ran out the limit: every skipped candidate must be covered
      const auto kept_ids = ids(kept);
      const std::set<VectorId> in(kept_ids.begin(), kept_ids.end());
      for (const auto& e : c) {
        if (in.contains(e.id)) continue;
        bool covered = false;
        for (const auto& r : kept) covered = covered || between(e.id, r.id) < e.distance;
        EXPECT_TRUE(covered) << "candidate " << e.id << " skipped but not covered";
      }
    }
    const auto filled = vsearch::select_heuristic(c, m, between, true);
    EXPECT_EQ(filled.size(), std::min(m, c.size()));
  }
}

// The schedule's test: two far-apart clusters. With simple selection, cluster-local links crowd out the links
// between them; the heuristic keeps the clusters connected. Judged by reachability from the entry point on layer 0,
// not by counting cross-cluster links: simple keeps a few (from early inserts) that are often one-way or start at
// unreachable nodes. Measured over 20 seeds: simple left nodes unreachable in 20/20 (2 to 354 of 600), the
// heuristic in 0/20. The test checks 5 seeds.
TEST(NeighbourSelection, TwoFarApartClustersStayConnectedOnlyWithTheHeuristic) {
  std::mt19937 rng(42);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const std::size_t per_cluster = 300, dim = 8;
  std::vector<std::vector<float>> pts;
  for (std::size_t i = 0; i < 2 * per_cluster; ++i) {
    std::vector<float> p(dim);
    for (auto& x : p) x = normal(rng);
    if (i % 2 == 1) p[0] += 100.0f;  // odd ids: the far cluster (interleaved inserts)
    pts.push_back(p);
  }
  auto build = [&](Selection selection, std::uint64_t seed) {
    HnswIndex index(dim, Metric::kL2, HnswParams{.m = 6, .ef_construction = 40, .seed = seed, .selection = selection});
    for (std::size_t i = 0; i < pts.size(); ++i) index.add(i, pts[i]);
    EXPECT_TRUE(index.check().ok()) << index.check().summary();
    return index;
  };
  auto cross_links = [&](const HnswIndex& index) {
    std::size_t cross = 0;
    for (NodeId a = 0; a < index.size(); ++a) {
      for (const NodeId b : index.graph().links(a, 0)) cross += (a % 2) != (b % 2) ? 1 : 0;
    }
    return cross;
  };
  auto unreachable = [&](const HnswIndex& index) {
    const auto& g = index.graph();
    std::vector<bool> seen(g.size(), false);
    std::queue<NodeId> todo;
    todo.push(g.entry_point());
    seen[g.entry_point()] = true;
    std::size_t reached = 1;
    while (!todo.empty()) {
      const NodeId cur = todo.front();
      todo.pop();
      for (const NodeId next : g.links(cur, 0)) {
        if (!seen[next]) {
          seen[next] = true;
          ++reached;
          todo.push(next);
        }
      }
    }
    return g.size() - reached;
  };
  for (std::uint64_t seed = 1; seed <= 5; ++seed) {
    const HnswIndex simple = build(Selection::kSimple, seed), heuristic = build(Selection::kHeuristic, seed);
    std::cout << "[ info ] two clusters, seed " << seed << ", layer 0: unreachable simple " << unreachable(simple)
              << ", heuristic " << unreachable(heuristic) << "; cross-cluster links simple " << cross_links(simple)
              << ", heuristic " << cross_links(heuristic) << "\n";
    EXPECT_GT(unreachable(simple), 0u) << "seed " << seed;
    EXPECT_EQ(unreachable(heuristic), 0u) << "seed " << seed;
    EXPECT_GT(cross_links(heuristic), 0u) << "seed " << seed;
  }
}
