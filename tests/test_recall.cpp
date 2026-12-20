#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/distance.hpp"
#include "vsearch/recall.hpp"

namespace fs = std::filesystem;
using vsearch::IntMatrix;
using vsearch::recall_at_k;
using vsearch::SearchResult;
using vsearch::VectorId;

namespace {
using Ids = std::vector<VectorId>;
using Truth = std::vector<std::int32_t>;
}  // namespace

TEST(Recall, TheLessonExample) {  // true {7,3,9,1,4}, returned [7,9,2,3,8] -> 3 of 5
  EXPECT_DOUBLE_EQ(recall_at_k(Ids{7, 9, 2, 3, 8}, Truth{7, 3, 9, 1, 4}, 5), 0.6);
}

TEST(Recall, OrderInsideTheTopKDoesNotMatter) {
  EXPECT_DOUBLE_EQ(recall_at_k(Ids{4, 1, 9, 3, 7}, Truth{7, 3, 9, 1, 4}, 5), 1.0);
}

TEST(Recall, OnlyTheFirstKOfEachSideCount) {
  // Truth has 10 ids, k = 2: only {1, 2} are wanted. found[2] = 2 is beyond k, so it doesn't count.
  EXPECT_DOUBLE_EQ(recall_at_k(Ids{1, 9, 2}, Truth{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 2), 0.5);
}

TEST(Recall, ARepeatedIdCountsOnce) { EXPECT_DOUBLE_EQ(recall_at_k(Ids{5, 5, 5}, Truth{5, 6, 7}, 3), 1.0 / 3.0); }

TEST(Recall, FewerResultsThanKCountAsMisses) {
  EXPECT_DOUBLE_EQ(recall_at_k(Ids{1}, Truth{1, 2, 3, 4}, 4), 0.25);
  EXPECT_DOUBLE_EQ(recall_at_k(Ids{}, Truth{1, 2}, 2), 0.0);
}

TEST(Recall, RejectsBadK) {
  EXPECT_THROW(recall_at_k(Ids{1}, Truth{1}, 0), std::invalid_argument);
  EXPECT_THROW(recall_at_k(Ids{1}, Truth{1, 2}, 3), std::invalid_argument);
}

TEST(Recall, MeanIsTheAverageOfPerQueryRecall) {
  const IntMatrix truth{3, 2, {1, 2, 3, 4, 5, 6}};
  const std::vector<std::vector<SearchResult>> results{
      {{1, 0.0f}, {2, 0.0f}},  // 1.0
      {{3, 0.0f}, {9, 0.0f}},  // 0.5
      {{8, 0.0f}, {9, 0.0f}},  // 0.0
  };
  EXPECT_DOUBLE_EQ(vsearch::mean_recall_at_k(results, truth, 2), 0.5);
  EXPECT_THROW(vsearch::mean_recall_at_k({{}}, truth, 2), std::invalid_argument);  // 1 result, 3 truth rows
}

// The referee checks the referee: our brute force against SIFT-small's official ground truth.
// Pass rule: at every rank, our distance equals the distance of the official id. Then any id that differs is
// an exact tie (SIFT distances are whole numbers < 2^24, so float computes them exactly: a tie is a real tie).
TEST(SiftSmall, BruteForceReproducesTheOfficialGroundTruth) {
  const fs::path dir = fs::path(VSEARCH_DATA_DIR) / "siftsmall";
  if (!fs::exists(dir / "siftsmall_base.fvecs")) GTEST_SKIP() << "run scripts/download_siftsmall.sh first";

  const auto base = vsearch::read_fvecs(dir / "siftsmall_base.fvecs");
  const auto queries = vsearch::read_fvecs(dir / "siftsmall_query.fvecs");
  const auto truth = vsearch::read_ivecs(dir / "siftsmall_groundtruth.ivecs");

  vsearch::BruteForceIndex index(base.dim, vsearch::Metric::kL2);
  for (std::size_t i = 0; i < base.rows; ++i) index.add(i, base.row(i));

  std::vector<std::vector<SearchResult>> results;
  std::size_t differing_ids = 0;
  for (std::size_t q = 0; q < queries.rows; ++q) {
    results.push_back(index.search(queries.row(q), truth.dim));
    const auto& ours = results.back();
    ASSERT_EQ(ours.size(), truth.dim);
    for (std::size_t r = 0; r < truth.dim; ++r) {
      const auto official = static_cast<std::size_t>(truth.row(q)[r]);
      const float official_distance = vsearch::l2_squared(queries.row(q), base.row(official));
      ASSERT_EQ(ours[r].distance, official_distance) << "query " << q << " rank " << r;
      // A differing id is a tie only if its own vector is at that distance (see test_sift1m.cpp).
      ASSERT_EQ(vsearch::l2_squared(queries.row(q), base.row(ours[r].id)), ours[r].distance) << "query " << q;
      if (ours[r].id != official) ++differing_ids;
    }
  }
  EXPECT_DOUBLE_EQ(vsearch::mean_recall_at_k(results, truth, 10), 1.0);
  RecordProperty("differing_ids_all_ties", static_cast<int>(differing_ids));
  std::cout << "[ info ] ids that differ from the official file (all exact ties): " << differing_ids << "\n";
}
