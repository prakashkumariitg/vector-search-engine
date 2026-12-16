#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <vector>

#include "vsearch/hnsw_index.hpp"
#include "vsearch/visited_table.hpp"

using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::Metric;
using vsearch::VisitedTable;

TEST(VisitedTable, MarksOncePerSearchAndStartForgetsEverything) {
  VisitedTable v;
  v.start();
  EXPECT_TRUE(v.first_visit(3));
  EXPECT_FALSE(v.first_visit(3));
  EXPECT_TRUE(v.first_visit(1000));  // grows on demand
  EXPECT_FALSE(v.first_visit(1000));
  v.start();
  EXPECT_TRUE(v.first_visit(3));
  EXPECT_TRUE(v.first_visit(1000));
}

// The danger: a node marked in search 1, then 2^32 - 1 searches later the epoch wraps back round to 1 and the
// stale mark matches again: "already visited" in a search that never saw it. The wrap must clear old marks.
TEST(VisitedTable, EpochWrapAroundClearsOldMarks) {
  VisitedTable v(8);
  v.start();  // epoch 1
  ASSERT_EQ(v.epoch(), 1u);
  EXPECT_TRUE(v.first_visit(5));  // stale mark: 1
  v.set_epoch_for_testing(0xFFFFFFFFu);
  v.start();  // wraps
  EXPECT_EQ(v.epoch(), 1u);
  EXPECT_TRUE(v.first_visit(5));  // fails if the old mark survived
  EXPECT_FALSE(v.first_visit(5));
}

// Searches reuse one table per thread; results must not depend on what earlier searches marked.
TEST(VisitedTable, RepeatedSearchesGiveIdenticalResults) {
  std::mt19937 rng(31);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  HnswIndex index(8, Metric::kL2, HnswParams{.m = 6, .ef_construction = 40});
  std::vector<std::vector<float>> pts(300, std::vector<float>(8));
  for (std::size_t i = 0; i < pts.size(); ++i) {
    for (auto& x : pts[i]) x = normal(rng);
    index.add(i, pts[i]);
  }
  std::vector<std::vector<vsearch::SearchResult>> first;
  for (const auto& p : pts) first.push_back(index.search(p, 5, 20));
  for (int round = 0; round < 3; ++round) {
    for (std::size_t i = 0; i < pts.size(); ++i) ASSERT_EQ(index.search(pts[i], 5, 20), first[i]);
  }
}

TEST(HnswMemory, CountsVectorsLinksAndHeaders) {
  HnswIndex empty(4, Metric::kL2, HnswParams{.m = 4});
  EXPECT_EQ(empty.memory().graph.links, 0u);

  std::mt19937 rng(32);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const std::size_t n = 1000, dim = 16;
  HnswIndex index(dim, Metric::kL2, HnswParams{.m = 8, .ef_construction = 40});
  std::vector<float> v(dim);
  for (std::size_t i = 0; i < n; ++i) {
    for (auto& x : v) x = normal(rng);
    index.add(i, v);
  }
  const auto m = index.memory();
  std::size_t links = 0, lists = 0;
  for (vsearch::NodeId node = 0; node < n; ++node) {
    for (int l = 0; l <= index.graph().level(node); ++l) {
      links += index.graph().links(node, l).size();
      ++lists;
    }
  }
  EXPECT_EQ(m.graph.links, links);
  EXPECT_GE(m.graph.link_bytes, links * sizeof(vsearch::NodeId));              // capacity >= size
  EXPECT_GE(m.graph.header_bytes, n * (sizeof(int) + sizeof(std::uint32_t)));  // level + upper offset per node
  EXPECT_LE(m.graph.allocations, 4u);  // flat layout (ADR 0015): four arrays, not one block per list
  EXPECT_GT(lists, n);
  EXPECT_GE(m.vector_bytes, n * dim * sizeof(float));
  EXPECT_LT(m.vector_bytes, 2 * n * dim * sizeof(float));
  EXPECT_GT(m.total(), m.vector_bytes + m.graph.total());  // ids counted too
}

// reserve(n) makes the vector storage and the layer-0 slots exact: each list is a slot of count + (cap + 1) links.
// Upper-layer slots depend on random levels, so they grow by doubling: at most twice what's needed.
TEST(HnswMemory, ReserveAndListCapacitiesAreExact) {
  std::mt19937 rng(33);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const std::size_t n = 500, dim = 8;
  HnswIndex index(dim, Metric::kL2, HnswParams{.m = 4, .ef_construction = 20});
  index.reserve(n);
  std::vector<float> v(dim);
  for (std::size_t i = 0; i < n; ++i) {
    for (auto& x : v) x = normal(rng);
    index.add(i, v);
  }
  EXPECT_EQ(index.memory().vector_bytes, n * dim * sizeof(float));
  const auto& g = index.graph();
  std::size_t upper = 0;
  for (vsearch::NodeId node = 0; node < n; ++node) {
    for (int l = 1; l <= g.level(node); ++l) upper += g.degree_cap(l) + 2;
  }
  const std::size_t level0 = n * (g.degree_cap(0) + 2);
  EXPECT_GE(index.memory().graph.link_bytes, (level0 + upper) * sizeof(vsearch::NodeId));
  EXPECT_LE(index.memory().graph.link_bytes, (level0 + 2 * upper) * sizeof(vsearch::NodeId));
}
