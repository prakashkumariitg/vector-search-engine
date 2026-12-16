#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "vsearch/layered_graph.hpp"
#include "vsearch/level_generator.hpp"

using vsearch::LayeredGraph;
using vsearch::LevelGenerator;
using vsearch::NodeId;

namespace {

// Share of n draws at level >= l, with its expected value M^-l and a 5-standard-deviation tolerance.
struct Share {
  double observed, expected, tolerance;
};
Share share_at_least(std::size_t m, int l, std::size_t n, std::uint64_t seed) {
  LevelGenerator gen(m, seed);
  std::size_t count = 0;
  for (std::size_t i = 0; i < n; ++i) count += gen.next() >= l ? 1 : 0;
  const double p = std::pow(static_cast<double>(m), -l);
  return {static_cast<double>(count) / static_cast<double>(n), p,
          5.0 * std::sqrt(p * (1.0 - p) / static_cast<double>(n))};
}

}  // namespace

TEST(LevelGenerator, ShareAtEachLevelIsMToTheMinusL) {
  for (const std::size_t m : {4u, 16u, 32u}) {
    for (const int l : {1, 2}) {
      const Share s = share_at_least(m, l, 100'000, 7);
      EXPECT_NEAR(s.observed, s.expected, s.tolerance) << "M=" << m << " level>=" << l;
    }
  }
}

TEST(LevelGenerator, MeanLevelIsOneOverMMinusOne) {  // E[level] = sum over l>=1 of M^-l = 1/(M-1)
  LevelGenerator gen(16, 11);
  const std::size_t n = 200'000;
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum += gen.next();
  EXPECT_NEAR(sum / static_cast<double>(n), 1.0 / 15.0, 0.003);
}

TEST(LevelGenerator, SameSeedSameLevelsDifferentSeedDifferentLevels) {
  LevelGenerator a(16, 99), b(16, 99), c(16, 100);
  std::vector<int> la, lb, lc;
  for (int i = 0; i < 5000; ++i) {
    la.push_back(a.next());
    lb.push_back(b.next());
    lc.push_back(c.next());
  }
  EXPECT_EQ(la, lb);
  EXPECT_NE(la, lc);
}

// Fixed values for seed 42, M = 4: CI runs this on GCC, Clang and MSVC, so it proves the levels are the same
// on every compiler (which std::uniform_real_distribution would not guarantee).
TEST(LevelGenerator, Seed42GivesTheSameLevelsOnEveryCompiler) {
  LevelGenerator gen(4, 42);
  std::vector<int> got;
  for (int i = 0; i < 40; ++i) got.push_back(gen.next());
  // Recorded with GCC 14 / MinGW on 14 Dec 2026.
  const std::vector<int> expected{1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 0, 0, 0,
                                  0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0};
  EXPECT_EQ(got, expected);
}

// U = 0 would give ln(0) = -infinity. It happens once in 2^53 draws, so sampling can't find it: test the
// extremes of the bits -> U mapping directly.
TEST(LevelGenerator, UIsNeverZeroAndAtMostOne) {
  EXPECT_EQ(LevelGenerator::unit_from_bits(0), 1.0);                        // all-zero bits -> U = 1
  EXPECT_EQ(LevelGenerator::unit_from_bits(~std::uint64_t{0}), 0x1.0p-53);  // all-one bits -> smallest U > 0
  const double worst = -std::log(LevelGenerator::unit_from_bits(~std::uint64_t{0})) / std::log(16.0);
  EXPECT_LT(worst, 14.0);  // the tallest level M = 16 can ever produce is 13
}

TEST(LevelGenerator, RejectsMBelowTwo) {
  EXPECT_THROW(LevelGenerator(1, 0), std::invalid_argument);
  EXPECT_THROW(LevelGenerator(0, 0), std::invalid_argument);
}

TEST(LevelGenerator, LayerSizesMatchTheLessonTable) {
  for (const std::size_t n : {10'000u, 1'000'000u}) {
    LayeredGraph g(16, 32);
    LevelGenerator gen(16, 2026);
    for (std::size_t i = 0; i < n; ++i) g.add_node(gen.next());
    std::cout << "[ info ] n=" << n << " M=16 layer sizes:";
    for (int l = 0; l <= g.max_level(); ++l) std::cout << " " << g.layer_size(l);
    std::cout << "  (expected n/16^l)\n";
    for (int l = 1; l <= 2; ++l) {
      const double expected = static_cast<double>(n) * std::pow(16.0, -l);
      EXPECT_NEAR(static_cast<double>(g.layer_size(l)), expected, 5.0 * std::sqrt(expected) + 1.0);
    }
  }
}

TEST(LayeredGraph, ANodeHasOneLinkListPerLayerUpToItsLevel) {
  LayeredGraph g(16, 32);
  const NodeId n = g.add_node(2);
  EXPECT_EQ(g.level(n), 2);
  for (int l = 0; l <= 2; ++l) EXPECT_TRUE(g.links(n, l).empty());
  EXPECT_THROW(g.links(n, 3), std::out_of_range);
  EXPECT_THROW(g.links(n, -1), std::out_of_range);
  EXPECT_THROW(g.links(7, 0), std::out_of_range);  // no such node
  g.add_link(n, 1, 5);
  EXPECT_TRUE(std::ranges::equal(g.links(n, 1), std::vector<NodeId>{5}));
  EXPECT_TRUE(g.links(n, 0).empty());
}

TEST(LayeredGraph, ATallerNodeBecomesTheEntryPoint) {
  LayeredGraph g(16, 32);
  EXPECT_EQ(g.entry_point(), LayeredGraph::kNoNode);
  EXPECT_EQ(g.max_level(), -1);
  const NodeId a = g.add_node(0);
  EXPECT_EQ(g.entry_point(), a);  // the first node is the entry point whatever its level
  const NodeId b = g.add_node(2);
  EXPECT_EQ(g.entry_point(), b);
  EXPECT_EQ(g.max_level(), 2);
  g.add_node(2);  // as tall, not taller: entry point stays
  EXPECT_EQ(g.entry_point(), b);
  const NodeId d = g.add_node(3);
  EXPECT_EQ(g.entry_point(), d);
  EXPECT_EQ(g.max_level(), 3);
}

TEST(LayeredGraph, CountsNodesPerLayerAndCapsDegree) {
  LayeredGraph g(16, 32);
  for (const int level : {0, 1, 0, 2, 1, 0}) g.add_node(level);
  EXPECT_EQ(g.size(), 6u);
  EXPECT_EQ(g.layer_size(0), 6u);
  EXPECT_EQ(g.layer_size(1), 3u);
  EXPECT_EQ(g.layer_size(2), 1u);
  EXPECT_EQ(g.layer_size(3), 0u);
  EXPECT_EQ(g.degree_cap(0), 32u);
  EXPECT_EQ(g.degree_cap(1), 16u);
  EXPECT_THROW(g.add_node(-1), std::invalid_argument);
  EXPECT_THROW(LayeredGraph(0, 32), std::invalid_argument);
}

// Flat layout (ADR 0015): each list is a fixed slot holding at most cap + 1 links; writing past it throws instead of
// overwriting the next node's slot.
TEST(LayeredGraphLayout, SlotsHoldCapPlusOneAndRejectMore) {
  LayeredGraph g(2, 3);  // caps: 2 upper, 3 layer 0 -> slots of 3 and 4 links
  const NodeId a = g.add_node(1), b = g.add_node(0);
  EXPECT_EQ(g.slot_capacity(0), 4u);
  EXPECT_EQ(g.slot_capacity(1), 3u);
  for (NodeId x : {1u, 2u, 3u, 4u}) g.add_link(a, 0, x);
  EXPECT_THROW(g.add_link(a, 0, 5), std::length_error);
  EXPECT_THROW(g.set_links(a, 1, {1, 2, 3, 4}), std::length_error);
  EXPECT_TRUE(g.links(b, 0).empty());  // the neighbouring slot is untouched
  g.set_links(a, 1, {7, 8, 9});
  EXPECT_TRUE(std::ranges::equal(g.links(a, 1), std::vector<NodeId>{7, 8, 9}));
  EXPECT_TRUE(std::ranges::equal(g.links(a, 0), std::vector<NodeId>{1, 2, 3, 4}));
  g.set_links(a, 0, {});
  EXPECT_TRUE(g.links(a, 0).empty());
}

// Growing without reserve moves the arrays many times; every list must survive the moves intact. (A view held
// across add_node would dangle: ASan in CI catches a use-after-free if code ever does that.)
TEST(LayeredGraphLayout, ListsSurviveGrowthWithoutReserve) {
  LayeredGraph g(4, 8);
  std::mt19937 rng(71);
  std::vector<std::vector<NodeId>> expected;
  for (NodeId n = 0; n < 5000; ++n) {
    const int level = static_cast<int>(rng() % 4 == 0 ? rng() % 3 : 0);
    g.add_node(level);
    std::vector<NodeId> mine;
    for (int l = 0; l <= level; ++l) {
      const NodeId value = n * 10 + static_cast<NodeId>(l);
      g.add_link(n, l, value);
      if (l == 0) mine.push_back(value);
    }
    expected.push_back(mine);
  }
  for (NodeId n = 0; n < 5000; ++n) {
    ASSERT_TRUE(std::ranges::equal(g.links(n, 0), expected[n])) << "node " << n;
    for (int l = 1; l <= g.level(n); ++l) {
      ASSERT_EQ(g.links(n, l).size(), 1u);
      ASSERT_EQ(g.links(n, l)[0], n * 10 + static_cast<NodeId>(l));
    }
  }
}
