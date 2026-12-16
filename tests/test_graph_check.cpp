#include <gtest/gtest.h>

#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "vsearch/graph_check.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/vecs_io.hpp"

using vsearch::check_graph;
using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::LayeredGraph;
using vsearch::Metric;
using vsearch::Selection;

namespace {

// The lesson's correct 3-node graph: caps 2 (upper) and 4 (layer 0); A level 1, B and C level 0.
// Layer 0: A -> {B, C}, B -> {A}, C -> {A}. Layer 1: A -> {}.
LayeredGraph lesson_graph() {
  LayeredGraph g(2, 4);
  const auto a = g.add_node(1), b = g.add_node(0), c = g.add_node(0);
  g.set_links(a, 0, {b, c});
  g.set_links(b, 0, {a});
  g.set_links(c, 0, {a});
  return g;
}

std::vector<std::vector<float>> random_points(std::size_t n, std::size_t dim, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<std::vector<float>> pts(n, std::vector<float>(dim));
  for (auto& p : pts) {
    for (auto& x : p) x = normal(rng);
  }
  return pts;
}

}  // namespace

TEST(GraphCheck, TheLessonGraphIsValidAndFullyReachable) {
  const auto report = check_graph(lesson_graph());
  EXPECT_TRUE(report.ok()) << report.summary();
  EXPECT_EQ(report.unreachable_per_layer, (std::vector<std::size_t>{0, 0}));
}

// Each corruption from the lesson must produce exactly one violation, naming the right rule and place.
TEST(GraphCheck, EachCorruptionIsReportedOnceAndPrecisely) {
  struct Case {
    std::string name;
    std::function<void(LayeredGraph&)> corrupt;
    std::string expected;
  };
  const std::vector<Case> cases{
      {"duplicate", [](LayeredGraph& g) { g.set_links(1, 0, {0, 0}); }, "node 1 layer 0: duplicate link to 0"},
      // Not side by side: the check sorts a copy first, so this must be found too (a planted bug that dropped the
      // sort survived every test until this case was added, Day 16).
      {"duplicate apart", [](LayeredGraph& g) { g.set_links(1, 0, {0, 2, 0}); }, "node 1 layer 0: duplicate link to 0"},
      {"self-link", [](LayeredGraph& g) { g.add_link(2, 0, 2); }, "node 2 layer 0: links to itself"},
      {"not on layer", [](LayeredGraph& g) { g.add_link(0, 1, 1); },
       "node 0 layer 1: link to node 1, which has level 0"},
      {"missing node", [](LayeredGraph& g) { g.add_link(0, 0, 7); },
       "node 0 layer 0: link to node 7, which doesn't exist"},
      {"over cap", [](LayeredGraph& g) { g.set_links(0, 0, {1, 2, 1, 2, 1}); }, "node 0 layer 0: 5 links, cap 4"},
  };
  for (const auto& c : cases) {
    LayeredGraph g = lesson_graph();
    c.corrupt(g);
    const auto report = check_graph(g);
    if (c.name == "over cap") {  // {1, 2, 1, 2, 1} is also full of duplicates: the cap line must be among them
      EXPECT_FALSE(report.ok());
      EXPECT_EQ(report.violations.front(), c.expected) << report.summary();
      continue;
    }
    ASSERT_EQ(report.violations.size(), 1u) << c.name << "\n" << report.summary();
    EXPECT_EQ(report.violations[0], c.expected) << c.name;
  }
}

// Rules 6 and 7 can't be broken through normal use; a corrupt file could (Day 16). Test hooks set those states.
TEST(GraphCheck, EntryPointAndLayerSizeCorruptionsAreReported) {
  {
    LayeredGraph g = lesson_graph();
    g.set_entry_point_for_testing(1, 1);  // B has level 0 but is named entry point of a 2-layer graph
    const auto report = check_graph(g);
    ASSERT_EQ(report.violations.size(), 1u) << report.summary();
    EXPECT_EQ(report.violations[0], "entry point 1 has level 0, top layer is 1");
    EXPECT_TRUE(report.unreachable_per_layer.empty());  // no walk from a bad entry point
  }
  {
    LayeredGraph g = lesson_graph();
    g.set_entry_point_for_testing(9, 1);
    const auto report = check_graph(g);
    ASSERT_EQ(report.violations.size(), 1u) << report.summary();
    EXPECT_EQ(report.violations[0], "entry point 9 doesn't exist");
  }
  {
    LayeredGraph g = lesson_graph();
    g.set_entry_point_for_testing(0, 0);  // A is the tallest (level 1) but the graph claims max level 0
    const auto report = check_graph(g);
    EXPECT_FALSE(report.ok());
    EXPECT_NE(report.summary().find("max level 0, tallest node has 1"), std::string::npos) << report.summary();
  }
  {
    LayeredGraph g = lesson_graph();
    g.set_layer_size_for_testing(0, 5);
    const auto report = check_graph(g);
    ASSERT_EQ(report.violations.size(), 1u) << report.summary();
    EXPECT_EQ(report.violations[0], "layer 0 size 5, recount 3");
  }
}

// Over the cap with distinct links: only the cap rule fires.
TEST(GraphCheck, OverCapWithDistinctLinksIsOneViolation) {
  LayeredGraph g(2, 2);
  const auto a = g.add_node(0), b = g.add_node(0), c = g.add_node(0), d = g.add_node(0);
  g.set_links(a, 0, {b, c, d});
  g.set_links(b, 0, {a});
  g.set_links(c, 0, {a});
  g.set_links(d, 0, {a});
  const auto report = check_graph(g);
  ASSERT_EQ(report.violations.size(), 1u) << report.summary();
  EXPECT_EQ(report.violations[0], "node 0 layer 0: 3 links, cap 2");
}

// Unreachable nodes are reported, not violations; the walk ignores corrupt links instead of following them.
TEST(GraphCheck, UnreachableNodesAreReportedNotViolations) {
  LayeredGraph g = lesson_graph();
  g.set_links(0, 0, {});  // A no longer leads anywhere on layer 0
  auto report = check_graph(g);
  EXPECT_TRUE(report.ok()) << report.summary();
  EXPECT_EQ(report.unreachable_per_layer, (std::vector<std::size_t>{2, 0}));

  g.set_links(0, 0, {9});  // a corrupt link: reported, and the walk must not read node 9
  report = check_graph(g);
  EXPECT_FALSE(report.ok());
  EXPECT_EQ(report.unreachable_per_layer, (std::vector<std::size_t>{2, 0}));
}

TEST(GraphCheck, EmptyAndSingleNodeGraphs) {
  EXPECT_TRUE(check_graph(LayeredGraph(4, 8)).ok());
  LayeredGraph one(4, 8);
  one.add_node(3);
  const auto report = check_graph(one);
  EXPECT_TRUE(report.ok()) << report.summary();
  EXPECT_EQ(report.unreachable_per_layer, (std::vector<std::size_t>{0, 0, 0, 0}));
}

TEST(GraphCheck, ViolationListIsCappedButCounted) {
  LayeredGraph g(2, 50);
  const auto a = g.add_node(0);
  const std::vector<vsearch::NodeId> self_links(30, a);  // 30 self-links (+ 29 duplicates) on a cap of 50
  g.set_links(a, 0, self_links);
  const auto report = check_graph(g);
  EXPECT_EQ(report.violations.size(), vsearch::GraphReport::kMaxViolations);
  EXPECT_EQ(report.violations_total, 59u);
  EXPECT_NE(report.summary().find("... and 39 more"), std::string::npos);
}

// Real graphs: both selection rules, two metrics; every rule holds and the index's own tables agree.
TEST(GraphCheck, BuiltIndexesPassForBothSelectionRulesAndMetrics) {
  const auto pts = random_points(1500, 12, 51);
  for (const Selection selection : {Selection::kHeuristic, Selection::kSimple}) {
    for (const Metric metric : {Metric::kL2, Metric::kInnerProduct}) {
      HnswIndex index(12, metric, HnswParams{.m = 6, .ef_construction = 40, .selection = selection});
      for (std::size_t i = 0; i < pts.size(); ++i) index.add(5000 + i, pts[i]);
      const auto report = index.check();
      EXPECT_TRUE(report.ok()) << report.summary();
      ASSERT_FALSE(report.unreachable_per_layer.empty());
      std::cout << "[ info ] " << (selection == Selection::kHeuristic ? "heuristic" : "simple   ") << ' '
                << (metric == Metric::kL2 ? "L2" : "IP") << ": " << report.summary() << "\n";
    }
  }
  HnswIndex empty(3, Metric::kL2);
  EXPECT_TRUE(empty.check().ok());
}

TEST(GraphCheck, SiftSmallPassesWithNothingUnreachable) {
  const std::string base = std::string(VSEARCH_DATA_DIR) + "/siftsmall/siftsmall_base.fvecs";
  if (!std::filesystem::exists(base)) GTEST_SKIP() << "SIFT-small not downloaded (scripts/download_siftsmall.sh)";
  const auto data = vsearch::read_fvecs(base);
  HnswIndex index(data.dim, Metric::kL2);
  index.reserve(data.rows);
  for (std::size_t i = 0; i < data.rows; ++i) index.add(i, data.row(i));
  const auto report = index.check();
  EXPECT_TRUE(report.ok()) << report.summary();
  for (const std::size_t u : report.unreachable_per_layer) EXPECT_EQ(u, 0u) << report.summary();
}
