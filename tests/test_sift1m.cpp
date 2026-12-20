// SIFT-1M (1,000,000 x 128 base vectors, 10,000 queries, top-100 ground truth), if downloaded with
// scripts/download_sift1m.sh. Skipped otherwise, e.g. in CI. The files are read once for the whole suite (512 MB).

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/distance.hpp"
#include "vsearch/vecs_io.hpp"

namespace fs = std::filesystem;

namespace {

const fs::path kDir = fs::path(VSEARCH_DATA_DIR) / "sift";

struct Sift1M {
  vsearch::FloatMatrix base, queries;
  vsearch::IntMatrix truth;
};

class Sift1MTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!fs::exists(kDir / "sift_base.fvecs")) return;
    data_ = std::make_unique<Sift1M>(Sift1M{vsearch::read_fvecs(kDir / "sift_base.fvecs"),
                                            vsearch::read_fvecs(kDir / "sift_query.fvecs"),
                                            vsearch::read_ivecs(kDir / "sift_groundtruth.ivecs")});
  }
  static void TearDownTestSuite() { data_.reset(); }
  void SetUp() override {
    if (!data_) GTEST_SKIP() << "SIFT-1M not downloaded (scripts/download_sift1m.sh)";
  }
  static std::unique_ptr<Sift1M> data_;
};
std::unique_ptr<Sift1M> Sift1MTest::data_;

}  // namespace

TEST_F(Sift1MTest, HasTheDocumentedShapeAndSizes) {
  // Each row is a 4-byte dimension field, then the values.
  EXPECT_EQ(fs::file_size(kDir / "sift_base.fvecs"), 1'000'000u * (4u + 128u * 4u));
  EXPECT_EQ(fs::file_size(kDir / "sift_query.fvecs"), 10'000u * (4u + 128u * 4u));
  EXPECT_EQ(fs::file_size(kDir / "sift_groundtruth.ivecs"), 10'000u * (4u + 100u * 4u));
  const Sift1M& d = *data_;
  EXPECT_EQ(d.base.rows, 1'000'000u);
  EXPECT_EQ(d.base.dim, 128u);
  EXPECT_EQ(d.queries.rows, 10'000u);
  EXPECT_EQ(d.queries.dim, 128u);
  EXPECT_EQ(d.truth.rows, 10'000u);
  EXPECT_EQ(d.truth.dim, 100u);

  for (const auto* m : {&d.base, &d.queries}) {
    for (const float v : m->values) {  // SIFT values are whole numbers 0..255 stored as floats
      ASSERT_GE(v, 0.0f);
      ASSERT_LE(v, 255.0f);
      ASSERT_EQ(v, static_cast<float>(static_cast<int>(v)));
    }
  }
  for (const std::int32_t id : d.truth.values) {  // ids are 0-based rows of the base file
    ASSERT_GE(id, 0);
    ASSERT_LT(id, 1'000'000);
  }
}

// The referee checks the referee at scale, on a sample of queries spread evenly over the 10,000 (all of them
// would take ~20 minutes of scalar brute force). Same pass rule as SIFT-small: at every rank our distance equals the
// official id's distance, so any id that differs is an exact tie (whole-number distances below 2^24 are exact in
// float). If the files were misread or corrupt, nearly every query would fail; a fault in even 1% of queries
// escapes a 1,000-query sample with probability 0.99^1000, about 4e-5. VSEARCH_SIFT1M_QUERIES sets the sample
// (default 100: about 15 s in Release).
TEST_F(Sift1MTest, BruteForceReproducesTheOfficialGroundTruthOnASample) {
  const Sift1M& d = *data_;
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)  // MSVC deprecates std::getenv (thread safety of the environment); a read is fine
#endif
  const char* env = std::getenv("VSEARCH_SIFT1M_QUERIES");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
  const std::size_t sample = env ? std::stoul(env) : 100;
  ASSERT_GE(sample, 1u);
  ASSERT_LE(sample, d.queries.rows);

  vsearch::BruteForceIndex index(d.base.dim, vsearch::Metric::kL2);
  for (std::size_t i = 0; i < d.base.rows; ++i) index.add(i, d.base.row(i));

  std::size_t differing_ids = 0;
  for (std::size_t s = 0; s < sample; ++s) {
    const std::size_t q = s * d.queries.rows / sample;
    const auto ours = index.search(d.queries.row(q), d.truth.dim);
    ASSERT_EQ(ours.size(), d.truth.dim);
    for (std::size_t r = 0; r < d.truth.dim; ++r) {
      const auto official = static_cast<std::size_t>(d.truth.row(q)[r]);
      ASSERT_EQ(ours[r].distance, vsearch::l2_squared(d.queries.row(q), d.base.row(official)))
          << "query " << q << " rank " << r;
      // A differing id is a tie only if its own vector is at that distance: checked, not assumed. (A planted bug
      // that cut ids to 16 bits kept every distance right, wrapped every id above 65,535, and passed without this.)
      ASSERT_EQ(vsearch::l2_squared(d.queries.row(q), d.base.row(ours[r].id)), ours[r].distance)
          << "query " << q << " rank " << r << ": id " << ours[r].id;
      if (ours[r].id != official) ++differing_ids;
    }
  }
  RecordProperty("queries_checked", static_cast<int>(sample));
  RecordProperty("differing_ids_all_ties", static_cast<int>(differing_ids));
  std::cout << "[ info ] " << sample << " queries x top-" << d.truth.dim << ": every distance equal; ids that differ "
            << "(all exact ties): " << differing_ids << "\n";
}
