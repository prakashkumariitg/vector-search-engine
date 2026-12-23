// Tombstone deletes (B8, ADR 0033). The tests pin: a deleted vector is never returned (by search, search_many or
// quantized search); k results still come back when the nearest nodes are all deleted (the stopping rule waits for
// a full beam); the results are the best live ones; ids are freed and can be added again as new nodes; size counts
// live vectors; the invariant check holds; save refuses while anything is deleted.
#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "vsearch/distance.hpp"
#include "vsearch/hnsw_index.hpp"

using vsearch::HnswIndex;
using vsearch::Metric;
using vsearch::SearchResult;

namespace {

std::vector<float> random_rows(std::size_t n, std::size_t dim, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> rows(n * dim);
  for (float& x : rows) x = normal(rng);
  return rows;
}

std::span<const float> row(const std::vector<float>& rows, std::size_t i, std::size_t dim) {
  return {rows.data() + i * dim, dim};
}

HnswIndex build(const std::vector<float>& rows, std::size_t dim) {
  HnswIndex index(dim, Metric::kL2, {.m = 8, .ef_construction = 64});
  for (std::size_t i = 0; i < rows.size() / dim; ++i) index.add(i, row(rows, i, dim));
  return index;
}

// The exact top k among the ids not in `deleted`, by brute force.
std::vector<std::uint64_t> live_truth(const std::vector<float>& rows, std::span<const float> q, std::size_t dim,
                                      std::size_t k, const std::set<std::uint64_t>& deleted) {
  std::vector<SearchResult> all;
  for (std::size_t i = 0; i < rows.size() / dim; ++i) {
    if (!deleted.contains(i)) all.push_back({i, vsearch::l2_squared(q, row(rows, i, dim))});
  }
  std::sort(all.begin(), all.end(), vsearch::closer);
  std::vector<std::uint64_t> ids;
  for (std::size_t i = 0; i < std::min(k, all.size()); ++i) ids.push_back(all[i].id);
  return ids;
}

}  // namespace

TEST(Delete, DeletedVectorsAreNeverReturnedAndKResultsStillComeBack) {
  const std::size_t dim = 12, n = 2000;
  const std::vector<float> rows = random_rows(n, dim, 1);
  HnswIndex index = build(rows, dim);
  std::set<std::uint64_t> deleted;
  for (std::uint64_t id = 0; id < n; id += 3) {
    ASSERT_TRUE(index.remove(id));
    deleted.insert(id);
  }
  EXPECT_EQ(index.size(), n - deleted.size());
  EXPECT_EQ(index.node_count(), n);
  EXPECT_EQ(index.deleted_count(), deleted.size());
  EXPECT_TRUE(index.check().ok()) << index.check().summary();
  // Queries include the deleted vectors themselves: their nearest node (distance 0) must not come back.
  std::vector<float> queries;
  for (std::size_t i = 0; i < 300; ++i) {
    const auto r = row(rows, i, dim);
    queries.insert(queries.end(), r.begin(), r.end());
  }
  const auto many = index.search_many(queries, 10, 40, 4);
  for (std::size_t j = 0; j < 300; ++j) {
    const auto one = index.search(row(queries, j, dim), 10, 40);
    ASSERT_EQ(one.size(), 10u);
    ASSERT_EQ(many[j].size(), 10u);
    for (std::size_t i = 0; i < 10; ++i) {
      EXPECT_FALSE(deleted.contains(one[i].id)) << "query " << j << " returned deleted id " << one[i].id;
      EXPECT_EQ(many[j][i].id, one[i].id);
    }
  }
}

TEST(Delete, RecallAgainstTheLiveTruthStaysHigh) {
  const std::size_t dim = 16, n = 3000;
  const std::vector<float> rows = random_rows(n, dim, 2);
  HnswIndex index = build(rows, dim);
  std::mt19937 rng(3);
  std::set<std::uint64_t> deleted;
  while (deleted.size() < n / 10) deleted.insert(rng() % n);
  for (const auto id : deleted) index.remove(id);
  const std::vector<float> queries = random_rows(100, dim, 4);
  double hits = 0;
  for (std::size_t j = 0; j < 100; ++j) {
    const auto truth = live_truth(rows, row(queries, j, dim), dim, 10, deleted);
    const std::set<std::uint64_t> t(truth.begin(), truth.end());
    for (const SearchResult& r : index.search(row(queries, j, dim), 10, 80)) hits += t.contains(r.id);
  }
  EXPECT_GE(hits / 1000.0, 0.95);
}

TEST(Delete, TheNearestNodesAllDeletedStillGivesKLiveResults) {
  // The 60 vectors nearest the query are deleted: the beam starts among tombstones. The old stopping rule ("the next
  // candidate is worse than the worst result") would stop with fewer than k live results; the filtered one waits
  // for a full beam.
  const std::size_t dim = 8, n = 1500;
  const std::vector<float> rows = random_rows(n, dim, 5);
  HnswIndex index = build(rows, dim);
  const auto q = row(rows, 0, dim);
  const auto nearest = live_truth(rows, q, dim, 60, {});
  const std::set<std::uint64_t> deleted(nearest.begin(), nearest.end());
  for (const auto id : nearest) index.remove(id);
  for (const std::size_t ef : {10u, 20u, 80u}) {
    const auto r = index.search(q, 10, ef);
    ASSERT_EQ(r.size(), 10u) << "ef " << ef;
    for (const SearchResult& x : r) EXPECT_FALSE(deleted.contains(x.id));
  }
  const auto truth = live_truth(rows, q, dim, 10, deleted);
  const auto r = index.search(q, 10, 200);
  int hits = 0;
  for (const SearchResult& x : r) hits += std::count(truth.begin(), truth.end(), x.id) > 0;
  EXPECT_GE(hits, 9);
}

TEST(Delete, EverythingDeletedGivesNoResults) {
  const std::size_t dim = 4;
  const std::vector<float> rows = random_rows(50, dim, 6);
  HnswIndex index = build(rows, dim);
  for (std::uint64_t id = 0; id < 50; ++id) index.remove(id);
  EXPECT_EQ(index.size(), 0u);
  EXPECT_TRUE(index.search(row(rows, 3, dim), 5, 20).empty());
  EXPECT_TRUE(index.check().ok()) << index.check().summary();
}

TEST(Delete, RemoveReportsWhetherTheIdWasThereAndFreesIt) {
  const std::size_t dim = 4;
  const std::vector<float> rows = random_rows(100, dim, 7);
  HnswIndex index = build(rows, dim);
  EXPECT_FALSE(index.remove(12345));  // never added
  EXPECT_TRUE(index.remove(5));
  EXPECT_FALSE(index.remove(5));  // already deleted
  EXPECT_FALSE(index.contains(5));
  EXPECT_EQ(index.deleted_count(), 1u);

  // Added again: a new node at the end; the old one stays a tombstone.
  const std::vector<float> fresh{9.0f, 9.0f, 9.0f, 9.0f};
  index.add(5, fresh);
  EXPECT_TRUE(index.contains(5));
  EXPECT_EQ(index.size(), 100u);
  EXPECT_EQ(index.node_count(), 101u);
  EXPECT_TRUE(index.check().ok()) << index.check().summary();
  auto r = index.search(fresh, 1, 20);
  ASSERT_EQ(r.size(), 1u);
  EXPECT_EQ(r[0].id, 5u);
  EXPECT_EQ(r[0].distance, 0.0f);
  r = index.search(row(rows, 5, dim), 3, 40);  // the old vector: its node is deleted, so no exact match
  for (const SearchResult& x : r) EXPECT_GT(x.distance, 0.0f);
  EXPECT_THROW(index.add(5, fresh), std::invalid_argument);  // live again: a duplicate now
}

TEST(Delete, QuantizedSearchSkipsDeletedVectorsToo) {
  const std::size_t dim = 16, n = 800;
  const std::vector<float> rows = random_rows(n, dim, 8);
  HnswIndex index = build(rows, dim);
  index.quantize();
  for (const std::size_t rerank : {0u, 20u}) {
    index.set_rerank(rerank);
    for (std::uint64_t id = 0; id < 40; ++id) index.remove(id);
    for (std::size_t j = 0; j < 40; ++j) {
      const auto r = index.search(row(rows, j, dim), 10, 40);
      ASSERT_EQ(r.size(), 10u);
      for (const SearchResult& x : r) EXPECT_GE(x.id, 40u);
    }
  }
}

TEST(Delete, SaveRefusesWhileAnythingIsDeleted) {
  const std::size_t dim = 4;
  const std::vector<float> rows = random_rows(30, dim, 9);
  HnswIndex index = build(rows, dim);
  std::stringstream before;
  index.save(before);  // nothing deleted: fine
  EXPECT_EQ(HnswIndex::load(before).deleted_count(), 0u);
  index.remove(3);
  std::stringstream after;
  EXPECT_THROW(index.save(after), std::logic_error);
}
