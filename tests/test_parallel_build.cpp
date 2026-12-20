// Parallel build (gate B6, ADR 0025): add_many links nodes on several threads.
// One thread must give exactly the graph add() gives; several threads give a different graph (linking order
// depends on timing) that must still pass every invariant, keep the same levels, and find the same neighbours
// about as well. These tests also give ThreadSanitizer real overlap: many threads writing one graph.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/hnsw_index.hpp"

using vsearch::BruteForceIndex;
using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::Metric;
using vsearch::SearchResult;
using vsearch::VectorId;

namespace {

constexpr std::size_t kDim = 16;

// Clustered points (harder than uniform noise: neighbours matter), row-major.
std::vector<float> clustered_rows(std::size_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> centre(0.0f, 4.0f), noise(0.0f, 1.0f);
  std::vector<std::vector<float>> centres(20, std::vector<float>(kDim));
  for (auto& c : centres) {
    for (float& x : c) x = centre(rng);
  }
  std::vector<float> rows(n * kDim);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& c = centres[rng() % centres.size()];
    for (std::size_t d = 0; d < kDim; ++d) rows[i * kDim + d] = c[d] + noise(rng);
  }
  return rows;
}

std::vector<VectorId> ids_from(VectorId start, std::size_t n) {
  std::vector<VectorId> ids(n);
  for (std::size_t i = 0; i < n; ++i) ids[i] = start + i;
  return ids;
}

std::span<const float> row(const std::vector<float>& rows, std::size_t i) {
  return std::span<const float>(rows).subspan(i * kDim, kDim);
}

std::string bytes_of(const HnswIndex& index) {
  std::ostringstream out;
  index.save(out);
  return out.str();
}

// Mean recall@10 of the index at ef against brute force, over the first `nq` rows of `queries`.
double recall_at_10(const HnswIndex& index, const BruteForceIndex& exact, const std::vector<float>& queries,
                    std::size_t nq, std::size_t ef) {
  double sum = 0;
  for (std::size_t q = 0; q < nq; ++q) {
    const auto want = exact.search(row(queries, q), 10);
    const auto got = index.search(row(queries, q), 10, ef);
    std::size_t hit = 0;
    for (const SearchResult& g : got) {
      hit += std::any_of(want.begin(), want.end(), [&](const SearchResult& w) { return w.id == g.id; }) ? 1 : 0;
    }
    sum += static_cast<double>(hit) / 10.0;
  }
  return sum / static_cast<double>(nq);
}

TEST(ParallelBuild, OneThreadIsIdenticalToAddingOneByOne) {
  for (const Metric metric : {Metric::kL2, Metric::kCosine}) {
    const std::vector<float> rows = clustered_rows(3000, 1);
    HnswIndex serial(kDim, metric, HnswParams{.m = 8, .ef_construction = 64});
    for (std::size_t i = 0; i < 3000; ++i) serial.add(i, row(rows, i));

    // Half by add(), then the rest as one batch: add_many continues an existing index too.
    HnswIndex batch(kDim, metric, HnswParams{.m = 8, .ef_construction = 64});
    for (std::size_t i = 0; i < 1000; ++i) batch.add(i, row(rows, i));
    batch.add_many(ids_from(1000, 2000), std::span<const float>(rows).subspan(1000 * kDim), 1);

    EXPECT_EQ(bytes_of(batch), bytes_of(serial)) << "metric " << static_cast<int>(metric);
  }
}

TEST(ParallelBuild, ManyThreadsGiveAValidGraphTheSameLevelsAndNoWorseRecallThanAnUnluckySeed) {
  constexpr std::size_t kN = 6000;
  const std::vector<float> rows = clustered_rows(kN, 2);
  const std::vector<float> queries = clustered_rows(200, 3);
  BruteForceIndex exact(kDim, Metric::kL2);
  for (std::size_t i = 0; i < kN; ++i) exact.add(i, row(rows, i));

  HnswIndex serial(kDim, Metric::kL2, HnswParams{.m = 8, .ef_construction = 64});
  serial.add_many(ids_from(0, kN), rows, 1);
  const double serial_recall = recall_at_10(serial, exact, queries, 200, 32);
  constexpr double kWorstSerialSeed = 0.742;  // lowest recall of seeds 1..12, one thread, measured 20 Dec 2026

  for (const std::size_t threads : {std::size_t{2}, std::size_t{4}, std::size_t{8}, std::size_t{16}}) {
    HnswIndex parallel(kDim, Metric::kL2, HnswParams{.m = 8, .ef_construction = 64});
    parallel.add_many(ids_from(0, kN), rows, threads);
    const auto report = parallel.check();
    ASSERT_TRUE(report.ok()) << threads << " threads:\n" << report.summary();
    EXPECT_EQ(parallel.graph().max_level(), serial.graph().max_level());
    for (int layer = 0; layer <= serial.graph().max_level(); ++layer) {
      EXPECT_EQ(parallel.graph().layer_size(layer), serial.graph().layer_size(layer));  // same levels
    }
    const double recall = recall_at_10(parallel, exact, queries, 200, 32);
    std::cout << "[ info ] " << threads << " threads: recall@10 " << recall << " (one thread " << serial_recall
              << ")\n";
    // One-sided, against the seed spread (ADR 0025): on this data recall at ef 32 varies 0.742-0.847 across 12
    // serial seeds, while parallel builds at one seed vary about 0.02 (higher or lower). A parallel build must
    // be no worse than a serial build with an unlucky seed; higher isn't a defect. (A two-sided 0.02 failed on
    // CI under TSan at 16 threads: 0.822 against 0.8015.)
    EXPECT_GE(recall, kWorstSerialSeed) << threads << " threads";
  }
}

// m = 2 makes many layers, so taller nodes keep arriving while others link: the entry-point path under load.
TEST(ParallelBuild, ManyLayersManyEntryPointChanges) {
  const std::vector<float> rows = clustered_rows(4000, 4);
  for (int round = 0; round < 3; ++round) {
    HnswIndex index(kDim, Metric::kL2, HnswParams{.m = 2, .ef_construction = 32});
    index.add_many(ids_from(0, 4000), rows, 8);
    const auto report = index.check();
    ASSERT_TRUE(report.ok()) << report.summary();
    EXPECT_GE(index.graph().max_level(), 5);
  }
}

// Few nodes, many threads, many rounds: many nodes are mid-insert at once, so the cases serial code never met
// (a node found by its own search because another thread already linked to it; two nodes picking each other)
// come up often. Every graph must pass the checker (no self-links, no duplicates, caps kept, all reachable).
TEST(ParallelBuild, CrowdedSmallGraphsStayValid) {
  const std::vector<float> rows = clustered_rows(400, 7);
  for (int round = 0; round < 40; ++round) {
    HnswIndex index(kDim, Metric::kL2, HnswParams{.m = 4, .ef_construction = 32});
    index.add_many(ids_from(0, 400), rows, 16);
    const auto report = index.check();
    ASSERT_TRUE(report.ok()) << "round " << round << ":\n" << report.summary();
  }
}

TEST(ParallelBuild, BadInputChangesNothing) {
  const std::vector<float> rows = clustered_rows(300, 5);
  HnswIndex index(kDim, Metric::kL2, HnswParams{.m = 8, .ef_construction = 32});
  index.add_many(ids_from(0, 100), std::span<const float>(rows).first(100 * kDim), 4);
  const std::string before = bytes_of(index);

  const auto rest = std::span<const float>(rows).subspan(100 * kDim);                // 200 rows
  EXPECT_THROW(index.add_many(ids_from(100, 199), rest, 4), std::invalid_argument);  // sizes don't match
  std::vector<VectorId> twice = ids_from(100, 200);
  twice[150] = twice[3];
  EXPECT_THROW(index.add_many(twice, rest, 4), std::invalid_argument);              // an id twice in the batch
  EXPECT_THROW(index.add_many(ids_from(50, 200), rest, 4), std::invalid_argument);  // ids already present
  std::vector<float> bad(rest.begin(), rest.end());
  bad[199 * kDim] = std::numeric_limits<float>::infinity();  // the last row isn't finite
  EXPECT_THROW(index.add_many(ids_from(100, 200), bad, 4), std::invalid_argument);
  EXPECT_EQ(bytes_of(index), before);

  index.add_many({}, {}, 4);  // an empty batch: nothing to do
  EXPECT_EQ(bytes_of(index), before);
  index.add_many(ids_from(100, 200), rest, 0);  // 0: one thread per hardware thread
  EXPECT_EQ(index.size(), 300u);
  EXPECT_TRUE(index.check().ok());
}

TEST(ParallelBuild, ABatchOfOneIntoAnEmptyIndex) {
  const std::vector<float> rows = clustered_rows(1, 6);
  HnswIndex index(kDim, Metric::kL2);
  index.add_many(ids_from(7, 1), rows, 8);
  EXPECT_TRUE(index.check().ok());
  const auto hits = index.search(row(rows, 0), 1, 10);
  ASSERT_EQ(hits.size(), 1u);
  EXPECT_EQ(hits[0].id, 7u);
}

}  // namespace
