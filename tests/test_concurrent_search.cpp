// Concurrent search (gate B6, ADR 0024). Searches only read the index; each thread has its own visited table.
// These tests check the answers (every thread gets exactly what a single-threaded search gets) and give
// ThreadSanitizer real overlap to look at: many threads, many queries, the same index, at the same time.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "vsearch/hnsw_index.hpp"
#include "vsearch/nsw_index.hpp"
#include "vsearch/visited_table.hpp"

using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::Metric;
using vsearch::NswIndex;
using vsearch::SearchResult;
using vsearch::SearchStats;
using vsearch::VisitedPool;
using vsearch::VisitedTable;

namespace {

constexpr std::size_t kDim = 16;

std::vector<float> random_rows(std::size_t n, std::mt19937& rng) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> rows(n * kDim);
  for (float& x : rows) x = normal(rng);
  return rows;
}

class ConcurrentSearch : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::mt19937 rng(7);
    const std::vector<float> base = random_rows(2000, rng);
    index_ = new HnswIndex(kDim, Metric::kL2, HnswParams{.m = 8, .ef_construction = 64});
    for (std::size_t i = 0; i < 2000; ++i) index_->add(i, std::span<const float>(base).subspan(i * kDim, kDim));
    queries_ = new std::vector<float>(random_rows(kQueries, rng));
    // The reference: one query at a time, on this thread.
    reference_ = new std::vector<std::vector<SearchResult>>();
    reference_total_ = 0;
    for (std::size_t q = 0; q < kQueries; ++q) {
      SearchStats s;
      reference_->push_back(index_->search(query(q), kK, kEf, &s));
      reference_total_ += s.distance_computations;
    }
  }
  static void TearDownTestSuite() {
    delete index_;
    delete queries_;
    delete reference_;
  }
  static std::span<const float> query(std::size_t q) {
    return std::span<const float>(*queries_).subspan(q * kDim, kDim);
  }

  static void expect_same(const std::vector<SearchResult>& got, const std::vector<SearchResult>& want, std::size_t q) {
    ASSERT_EQ(got.size(), want.size()) << "query " << q;
    for (std::size_t r = 0; r < got.size(); ++r) {
      ASSERT_EQ(got[r].id, want[r].id) << "query " << q << " rank " << r;
      ASSERT_EQ(got[r].distance, want[r].distance) << "query " << q << " rank " << r;  // exact: same work
    }
  }

  static constexpr std::size_t kQueries = 400;
  static constexpr std::size_t kK = 10;
  static constexpr std::size_t kEf = 40;
  static inline HnswIndex* index_ = nullptr;
  static inline std::vector<float>* queries_ = nullptr;
  static inline std::vector<std::vector<SearchResult>>* reference_ = nullptr;
  static inline std::size_t reference_total_ = 0;
};

TEST_F(ConcurrentSearch, SearchManyEqualsOneAtATimeForEveryThreadCount) {
  for (const std::size_t threads : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{8}, std::size_t{16}}) {
    SearchStats s;
    const auto got = index_->search_many(*queries_, kK, kEf, threads, &s);
    ASSERT_EQ(got.size(), kQueries) << threads << " threads";
    for (std::size_t q = 0; q < kQueries; ++q) expect_same(got[q], (*reference_)[q], q);
    EXPECT_EQ(s.distance_computations, reference_total_) << threads << " threads";
  }
}

// Plain threads calling search() on one shared index, several rounds each, all starting together: the case
// ThreadSanitizer needs to see (a shared visited table or a stray write would show up here as a race).
TEST_F(ConcurrentSearch, ThreadsCallingSearchOnOneIndexAllGetTheReferenceAnswers) {
  constexpr std::size_t kThreads = 8;
  constexpr std::size_t kRounds = 3;
  std::vector<std::vector<std::vector<SearchResult>>> got(kThreads);
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < kThreads; ++t) {
    pool.emplace_back([t, &got] {
      for (std::size_t round = 0; round < kRounds; ++round) {
        for (std::size_t i = 0; i < kQueries; ++i) {
          const std::size_t q = (i + t * 50) % kQueries;  // threads start apart
          if (round == kRounds - 1) {
            got[t].push_back(index_->search(query(q), kK, kEf));
          } else {
            (void)index_->search(query(q), kK, kEf);
          }
        }
      }
    });
  }
  for (std::thread& th : pool) th.join();
  for (std::size_t t = 0; t < kThreads; ++t) {
    ASSERT_EQ(got[t].size(), kQueries);
    for (std::size_t i = 0; i < kQueries; ++i) {
      const std::size_t q = (i + t * 50) % kQueries;
      expect_same(got[t][i], (*reference_)[q], q);
    }
  }
}

TEST_F(ConcurrentSearch, ZeroThreadsMeansOnePerHardwareThread) {
  const auto got = index_->search_many(*queries_, kK, kEf, 0);
  for (std::size_t q = 0; q < kQueries; ++q) expect_same(got[q], (*reference_)[q], q);
}

TEST_F(ConcurrentSearch, MoreThreadsThanQueriesAndNoQueries) {
  const auto three = index_->search_many(std::span<const float>(*queries_).first(3 * kDim), kK, kEf, 16);
  ASSERT_EQ(three.size(), 3u);
  for (std::size_t q = 0; q < 3; ++q) expect_same(three[q], (*reference_)[q], q);
  SearchStats s{.distance_computations = 99};
  EXPECT_TRUE(index_->search_many({}, kK, kEf, 4, &s).empty());
  EXPECT_EQ(s.distance_computations, 0u);
}

TEST_F(ConcurrentSearch, RejectsAPartialVectorAndPassesOnAQueryError) {
  EXPECT_THROW((void)index_->search_many(std::span<const float>(*queries_).first(kDim + 1), kK, kEf, 2),
               std::invalid_argument);
  std::vector<float> bad(*queries_);
  bad[123 * kDim + 5] = std::numeric_limits<float>::quiet_NaN();  // query 123 isn't finite
  for (const std::size_t threads : {std::size_t{1}, std::size_t{4}}) {
    EXPECT_THROW((void)index_->search_many(bad, kK, kEf, threads), std::invalid_argument) << threads << " threads";
  }
}

// The pool behind concurrent search: tables are reused, two at once are different tables, a copy starts empty.
TEST(VisitedPool, ReusesTablesAndNeverHandsOneOutTwice) {
  VisitedPool pool;
  EXPECT_EQ(pool.idle(), 0u);
  const VisitedTable* first = nullptr;
  {
    const VisitedPool::Lease a = pool.borrow();
    const VisitedPool::Lease b = pool.borrow();
    EXPECT_NE(&*a, &*b);  // held at the same time: two tables
    first = &*a;
  }
  EXPECT_EQ(pool.idle(), 2u);  // both came back
  {
    const VisitedPool::Lease c = pool.borrow();
    const VisitedPool::Lease d = pool.borrow();
    EXPECT_TRUE(&*c == first || &*d == first);  // reused, not reallocated
    EXPECT_EQ(pool.idle(), 0u);
  }
  const VisitedPool copy(pool);
  EXPECT_EQ(copy.idle(), 0u);  // scratch isn't copied
  EXPECT_EQ(pool.idle(), 2u);
}

// NswIndex searches the same way (its own pool): the same many-threads check.
TEST(ConcurrentNswSearch, ThreadsGetTheSingleThreadedAnswers) {
  std::mt19937 rng(11);
  const std::vector<float> base = random_rows(1000, rng);
  const std::vector<float> queries = random_rows(200, rng);
  NswIndex index(kDim, Metric::kL2);
  for (std::size_t i = 0; i < 1000; ++i) index.add(i, std::span<const float>(base).subspan(i * kDim, kDim));
  auto q = [&](std::size_t i) { return std::span<const float>(queries).subspan(i * kDim, kDim); };
  std::vector<std::vector<SearchResult>> want;
  for (std::size_t i = 0; i < 200; ++i) want.push_back(index.search(q(i), 10, 32));
  std::vector<std::vector<std::vector<SearchResult>>> got(8);
  std::vector<std::thread> pool;
  for (std::size_t t = 0; t < 8; ++t) {
    pool.emplace_back([&, t] {
      for (std::size_t i = 0; i < 200; ++i) got[t].push_back(index.search(q(i), 10, 32));
    });
  }
  for (std::thread& th : pool) th.join();
  for (std::size_t t = 0; t < 8; ++t) {
    for (std::size_t i = 0; i < 200; ++i) {
      ASSERT_EQ(got[t][i].size(), want[i].size());
      for (std::size_t r = 0; r < want[i].size(); ++r) {
        ASSERT_EQ(got[t][i][r].id, want[i][r].id) << "thread " << t << " query " << i;
        ASSERT_EQ(got[t][i][r].distance, want[i][r].distance);
      }
    }
  }
}

}  // namespace
