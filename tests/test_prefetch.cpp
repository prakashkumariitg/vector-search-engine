// Software prefetching in search (B7, ADR 0028). Prefetching is a hint, so the tests check that it never changes
// an answer, that search_layer asks for each new neighbour exactly once and before any of that batch's distances,
// and that the knob behaves (default, clamping, not saved). With no prefetch function, search_layer runs the
// original one-pass loop; the tests that pass one exercise the two-pass loop.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <sstream>
#include <vector>

#include "vsearch/graph_search.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/prefetch.hpp"

using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::Metric;
using vsearch::NodeId;
using vsearch::SearchResult;
using vsearch::SearchStats;

namespace {

std::vector<float> random_rows(std::size_t n, std::size_t dim, std::mt19937& rng) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> rows(n * dim);
  for (float& x : rows) x = normal(rng);
  return rows;
}

HnswIndex build(std::size_t n, std::size_t dim, Metric metric, std::uint64_t seed) {
  std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
  const auto rows = random_rows(n, dim, rng);
  HnswParams params;
  params.m = 8;
  params.ef_construction = 64;
  params.seed = seed;
  HnswIndex index(dim, metric, params);
  for (std::size_t i = 0; i < n; ++i) index.add(i, std::span<const float>(rows).subspan(i * dim, dim));
  return index;
}

// Every field of every result, bit for bit: ids, and distances compared as floats with ==.
void expect_same(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].id, b[i].id) << "rank " << i;
    EXPECT_EQ(a[i].distance, b[i].distance) << "rank " << i;
  }
}

}  // namespace

TEST(Prefetch, NeverChangesAnAnswerForAnyLineCountMetricOrDimension) {
  // dim 3: a vector is 12 bytes (one line; asking for 8 must be clamped); dim 128: 8 lines, as SIFT;
  // dim 100: 400 bytes, 6.25 lines (the last one partial).
  for (const std::size_t dim : {std::size_t{3}, std::size_t{100}, std::size_t{128}}) {
    for (const Metric metric : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
      HnswIndex index = build(1500, dim, metric, 11 + dim);
      std::mt19937 rng(5);
      const auto queries = random_rows(40, dim, rng);
      for (const std::size_t ef : {std::size_t{10}, std::size_t{64}}) {
        index.set_prefetch_lines(0);
        std::vector<std::vector<SearchResult>> off;
        std::vector<std::size_t> off_count;
        for (std::size_t q = 0; q < 40; ++q) {
          SearchStats s;
          off.push_back(index.search(std::span<const float>(queries).subspan(q * dim, dim), 10, ef, &s));
          off_count.push_back(s.distance_computations);
        }
        for (const std::size_t lines : {std::size_t{1}, std::size_t{2}, std::size_t{8}, std::size_t{1000}}) {
          index.set_prefetch_lines(lines);
          for (std::size_t q = 0; q < 40; ++q) {
            SearchStats s;
            const auto on = index.search(std::span<const float>(queries).subspan(q * dim, dim), 10, ef, &s);
            expect_same(off[q], on);
            EXPECT_EQ(off_count[q], s.distance_computations) << "the same work, not just the same answer";
          }
          // search_many goes through the same search: the same answers on several threads.
          const auto many = index.search_many(queries, 10, ef, 4);
          for (std::size_t q = 0; q < 40; ++q) expect_same(off[q], many[q]);
        }
      }
    }
  }
}

TEST(Prefetch, SearchLayerAsksForEachNewNeighbourOnceAndBeforeItsBatchDistances) {
  // A ring of 60 points, each linked to its 4 nearest on the ring. Record the order of prefetch and distance calls.
  constexpr NodeId n = 60;
  std::vector<std::vector<NodeId>> links(n);
  for (NodeId i = 0; i < n; ++i) {
    for (const int d : {1, 2}) {
      links[i].push_back((i + static_cast<NodeId>(d)) % n);
      links[i].push_back((i + n - static_cast<NodeId>(d)) % n);
    }
  }
  struct Event {
    bool prefetch;
    NodeId node;
  };
  std::vector<Event> events;
  const float target = 41.0f;
  auto ring_distance = [&](NodeId node) {
    const float d = std::abs(static_cast<float>(node) - target);
    return std::min(d, static_cast<float>(n) - d);
  };
  vsearch::VisitedTable visited;
  const NodeId entry[] = {0};
  const auto found = vsearch::search_layer(
      entry, 6, [&](NodeId x) -> const std::vector<NodeId>& { return links[x]; },
      [&](NodeId x) {
        events.push_back({false, x});
        return ring_distance(x);
      },
      visited, [&](NodeId x) { events.push_back({true, x}); });
  ASSERT_FALSE(found.empty());
  EXPECT_EQ(found.front().id, 41u);

  // The entry point is offered directly (no prefetch); every other distance was prefetched exactly once, earlier,
  // and nothing is prefetched without its distance following (only new neighbours are prefetched).
  std::vector<int> prefetched(n, 0);
  std::vector<int> measured(n, 0);
  std::size_t distances = 0;
  for (const Event& e : events) {
    if (e.prefetch) {
      ++prefetched[e.node];
      EXPECT_EQ(measured[e.node], 0) << "prefetched after its distance: node " << e.node;
    } else {
      ++measured[e.node];
      ++distances;
      if (e.node != 0) {
        EXPECT_EQ(prefetched[e.node], 1) << "distance without a prefetch: node " << e.node;
      }
    }
  }
  for (NodeId i = 0; i < n; ++i) {
    EXPECT_LE(measured[i], 1) << "distance computed twice: node " << i;
    EXPECT_EQ(prefetched[i], i == 0 ? 0 : measured[i]) << "node " << i;
  }
  // Batches: once a distance of a batch has been computed, the next prefetch starts a new batch, so within one
  // run of prefetches every node's distance comes after the whole run. Equivalently, no prefetch ever comes
  // between two distances of the same batch: check that the sequence is P..P D..D P..P D..D ...
  std::size_t i = 1;  // events[0] is the entry point's distance
  std::size_t largest_batch = 0;
  while (i < events.size()) {
    std::vector<NodeId> batch;
    while (i < events.size() && events[i].prefetch) batch.push_back(events[i++].node);
    largest_batch = std::max(largest_batch, batch.size());
    std::size_t k = 0;
    while (i < events.size() && !events[i].prefetch) {
      ASSERT_LT(k, batch.size());
      EXPECT_EQ(events[i++].node, batch[k++]) << "distances in prefetch order";
    }
    EXPECT_EQ(k, batch.size());
  }
  // The entry point's 4 neighbours are all new: a prefetch issued just before its own distance would make every
  // batch one node long and pass the checks above, while hiding no latency at all.
  EXPECT_EQ(largest_batch, 4u);
  EXPECT_GT(distances, 6u);
}

TEST(Prefetch, ListsLongerThanOneBatchGiveTheSameAnswerAsWithoutPrefetching) {
  // A star: node 0 linked to 200 leaves on a line, more than the 64-node batch. With and without a prefetch
  // function, the same nodes in the same order, and every leaf examined once.
  constexpr NodeId n = 201;
  std::vector<std::vector<NodeId>> links(n);
  for (NodeId leaf = 1; leaf < n; ++leaf) {
    links[0].push_back(leaf);
    links[leaf].push_back(0);
  }
  auto distance = [](NodeId x) { return std::abs(static_cast<float>(x) - 150.5f); };
  auto neighbours = [&](NodeId x) -> const std::vector<NodeId>& { return links[x]; };
  const NodeId entry[] = {0};
  for (const std::size_t ef : {std::size_t{1}, std::size_t{10}, std::size_t{300}}) {
    vsearch::VisitedTable v1;
    vsearch::VisitedTable v2;
    std::size_t prefetches = 0;
    std::vector<NodeId> order_plain;
    std::vector<NodeId> order_prefetch;
    const auto plain = vsearch::search_layer(
        entry, ef, neighbours,
        [&](NodeId x) {
          order_plain.push_back(x);
          return distance(x);
        },
        v1);
    const auto with = vsearch::search_layer(
        entry, ef, neighbours,
        [&](NodeId x) {
          order_prefetch.push_back(x);
          return distance(x);
        },
        v2, [&](NodeId) { ++prefetches; });
    expect_same(plain, with);
    EXPECT_EQ(order_plain, order_prefetch) << "ef " << ef;
    EXPECT_EQ(order_plain.size(), static_cast<std::size_t>(n)) << "every leaf examined once";
    EXPECT_EQ(prefetches, static_cast<std::size_t>(n - 1));
  }
}

TEST(Prefetch, TheKnobDefaultsToEightLinesIsSetAndIsNotSaved) {
  HnswIndex index = build(300, 16, Metric::kL2, 3);
  EXPECT_EQ(index.prefetch_lines(), 8u);
  index.set_prefetch_lines(2);
  EXPECT_EQ(index.prefetch_lines(), 2u);
  std::stringstream file;
  index.save(file);
  EXPECT_EQ(HnswIndex::load(file).prefetch_lines(), 8u) << "a search setting, not part of the index";
}

TEST(Prefetch, TheHintIsHarmlessOnAnyAddress) {
  // Prefetches never fault: not an address we use, but the property the hint relies on.
  const float x = 1.0f;
  vsearch::prefetch_read(&x);
  vsearch::prefetch_read(nullptr);
  SUCCEED();
}
