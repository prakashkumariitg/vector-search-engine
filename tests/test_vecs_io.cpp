#include "vsearch/vecs_io.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using vsearch::FloatMatrix;
using vsearch::IntMatrix;

namespace {

// A fresh file path per test, removed afterwards.
class VecsIo : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    dir_ = fs::temp_directory_path() / ("vsearch_test_" + std::string(info->name()));
    fs::create_directories(dir_);
  }
  void TearDown() override { fs::remove_all(dir_); }

  fs::path file(const std::string& name) const { return dir_ / name; }

  // Writes raw bytes, to build files exactly as the format describes them (or broken on purpose).
  fs::path write_bytes(const std::string& name, const std::vector<unsigned char>& bytes) const {
    const fs::path p = file(name);
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return p;
  }

  fs::path dir_;
};

// Expects the call to throw std::runtime_error whose message contains `part`.
template <typename F>
void expect_error_containing(F&& call, const std::string& part) {
  try {
    call();
    ADD_FAILURE() << "expected an error containing \"" << part << "\"";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find(part), std::string::npos) << "message was: " << e.what();
  }
}

}  // namespace

// The exact bytes from the format description: d = 3, then 1.0f, 2.0f, 3.0f, little-endian.
TEST_F(VecsIo, ReadsTheDocumentedBytes) {
  const auto p = write_bytes("one.fvecs", {0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3F,
                                           0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x40});
  const FloatMatrix m = vsearch::read_fvecs(p);
  ASSERT_EQ(m.rows, 1u);
  ASSERT_EQ(m.dim, 3u);
  EXPECT_EQ(m.values, (std::vector<float>{1.0f, 2.0f, 3.0f}));
}

// Bytes that Windows text mode would change: 0D 0A (CR LF -> LF) and 1A (treated as end of file).
// Passes only if the file is read in binary mode.
TEST_F(VecsIo, ReadsBytesThatTextModeWouldMangle) {
  const std::vector<unsigned char> payload{0x0D, 0x0A, 0x1A, 0x3F, 0x1A, 0x0D, 0x0A, 0x40};
  std::vector<unsigned char> bytes{0x02, 0x00, 0x00, 0x00};  // d = 2
  bytes.insert(bytes.end(), payload.begin(), payload.end());
  bytes.insert(bytes.end(), {0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0x40});  // 1.0f, 2.0f
  const FloatMatrix m = vsearch::read_fvecs(write_bytes("mangle.fvecs", bytes));

  ASSERT_EQ(m.rows, 2u);
  EXPECT_EQ(std::memcmp(m.values.data(), payload.data(), payload.size()), 0);  // row 0 bit-for-bit
  EXPECT_EQ(m.values[2], 1.0f);  // row 1 still lines up
  EXPECT_EQ(m.values[3], 2.0f);
}

TEST_F(VecsIo, ReadsAnIvecsRow) {
  const auto p = write_bytes("id.ivecs", {0x01, 0x00, 0x00, 0x00, 0x02, 0x01, 0x00, 0x00});  // d = 1, id 258
  const IntMatrix m = vsearch::read_ivecs(p);
  ASSERT_EQ(m.rows, 1u);
  EXPECT_EQ(m.values[0], 258);
}

TEST_F(VecsIo, WriteThenReadGivesTheSameMatrix) {
  FloatMatrix f{3, 2, {1.5f, -2.0f, 0.0f, 1e-30f, 3.25f, 255.0f}};
  vsearch::write_fvecs(file("m.fvecs"), f);
  const FloatMatrix f2 = vsearch::read_fvecs(file("m.fvecs"));
  EXPECT_EQ(f2.rows, 3u);
  EXPECT_EQ(f2.dim, 2u);
  EXPECT_EQ(f2.values, f.values);  // bit-for-bit: binary has no rounding
  EXPECT_EQ(fs::file_size(file("m.fvecs")), 3u * (4u + 2u * 4u));

  IntMatrix i{2, 3, {0, 1, 2, 9999, -1, 7}};
  vsearch::write_ivecs(file("m.ivecs"), i);
  EXPECT_EQ(vsearch::read_ivecs(file("m.ivecs")).values, i.values);
}

TEST_F(VecsIo, RowGivesAViewOfOneRow) {
  const FloatMatrix m{2, 3, {1, 2, 3, 4, 5, 6}};
  const auto r = m.row(1);
  ASSERT_EQ(r.size(), 3u);
  EXPECT_EQ(r[0], 4.0f);
  EXPECT_EQ(r[2], 6.0f);
}

TEST_F(VecsIo, MaxRowsReadsOnlyTheFirstRows) {
  vsearch::write_fvecs(file("m.fvecs"), FloatMatrix{4, 1, {10, 20, 30, 40}});
  const FloatMatrix m = vsearch::read_fvecs(file("m.fvecs"), 2);
  EXPECT_EQ(m.rows, 2u);
  EXPECT_EQ(m.values, (std::vector<float>{10, 20}));
  EXPECT_EQ(vsearch::read_fvecs(file("m.fvecs"), 0).rows, 0u);
}

TEST_F(VecsIo, EmptyFileHasNoRows) {
  const FloatMatrix m = vsearch::read_fvecs(write_bytes("empty.fvecs", {}));
  EXPECT_EQ(m.rows, 0u);
  EXPECT_EQ(m.dim, 0u);
}

TEST_F(VecsIo, RejectsAMissingFile) {
  expect_error_containing([&] { vsearch::read_fvecs(file("nope.fvecs")); }, "cannot open");
}

TEST_F(VecsIo, RejectsARowCutShort) {
  // Row 0 complete (d = 2), row 1 has d = 2 but only one value: a download that stopped early.
  const auto p = write_bytes("cut.fvecs", {0x02, 0, 0, 0, 0, 0, 0x80, 0x3F, 0, 0, 0x80, 0x3F,
                                           0x02, 0, 0, 0, 0, 0, 0x80, 0x3F});
  expect_error_containing([&] { vsearch::read_fvecs(p); }, "row 1: expected 8 bytes of values, got 4");
}

TEST_F(VecsIo, RejectsAFileEndingInsideTheDimension) {
  const auto p = write_bytes("cut.fvecs", {0x01, 0, 0, 0, 0, 0, 0x80, 0x3F, 0x01, 0x00});
  expect_error_containing([&] { vsearch::read_fvecs(p); }, "row 1: file ends inside the dimension");
}

TEST_F(VecsIo, RejectsARowWithADifferentDimension) {
  const auto p = write_bytes("mixed.fvecs", {0x01, 0, 0, 0, 0, 0, 0x80, 0x3F,
                                             0x02, 0, 0, 0, 0, 0, 0x80, 0x3F, 0, 0, 0x80, 0x3F});
  expect_error_containing([&] { vsearch::read_fvecs(p); }, "row 1: dimension 2, but row 0 has 1");
}

TEST_F(VecsIo, RejectsAnImpossibleDimension) {
  const auto zero = write_bytes("zero.fvecs", {0, 0, 0, 0});
  expect_error_containing([&] { vsearch::read_fvecs(zero); }, "dimension 0 is not in");
  const auto negative = write_bytes("neg.fvecs", {0xFF, 0xFF, 0xFF, 0xFF});  // -1
  expect_error_containing([&] { vsearch::read_fvecs(negative); }, "dimension -1 is not in");
  const auto huge = write_bytes("huge.fvecs", {0x00, 0x00, 0x00, 0x10});  // 268,435,456
  expect_error_containing([&] { vsearch::read_fvecs(huge); }, "is not in");
}

TEST_F(VecsIo, WriterRejectsAnInconsistentMatrix) {
  EXPECT_THROW(vsearch::write_fvecs(file("bad.fvecs"), FloatMatrix{2, 3, {1, 2, 3}}), std::invalid_argument);
  EXPECT_THROW(vsearch::write_fvecs(file("bad.fvecs"), FloatMatrix{0, 0, {}}), std::invalid_argument);
}

// The real dataset, if downloaded (scripts/download_siftsmall.sh). Skipped otherwise, e.g. in CI.
TEST(SiftSmall, HasTheDocumentedShapeAndSizes) {
  const fs::path dir = fs::path(VSEARCH_DATA_DIR) / "siftsmall";
  if (!fs::exists(dir / "siftsmall_base.fvecs")) GTEST_SKIP() << "run scripts/download_siftsmall.sh first";

  EXPECT_EQ(fs::file_size(dir / "siftsmall_base.fvecs"), 10000u * 516u);
  const FloatMatrix base = vsearch::read_fvecs(dir / "siftsmall_base.fvecs");
  const FloatMatrix queries = vsearch::read_fvecs(dir / "siftsmall_query.fvecs");
  const IntMatrix truth = vsearch::read_ivecs(dir / "siftsmall_groundtruth.ivecs");

  EXPECT_EQ(base.rows, 10000u);
  EXPECT_EQ(base.dim, 128u);
  EXPECT_EQ(queries.rows, 100u);
  EXPECT_EQ(queries.dim, 128u);
  EXPECT_EQ(truth.rows, 100u);
  EXPECT_EQ(truth.dim, 100u);

  for (const float v : base.values) {  // SIFT values are whole numbers 0..255 stored as floats
    ASSERT_GE(v, 0.0f);
    ASSERT_LE(v, 255.0f);
    ASSERT_EQ(v, static_cast<float>(static_cast<int>(v)));
  }
  for (const std::int32_t id : truth.values) {  // ids are 0-based rows of the base file
    ASSERT_GE(id, 0);
    ASSERT_LT(id, 10000);
  }
}
