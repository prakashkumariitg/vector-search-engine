#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "vsearch/hnsw_index.hpp"

using vsearch::FormatError;
using vsearch::HnswIndex;
using vsearch::HnswParams;
using vsearch::Metric;
using vsearch::NodeId;

namespace {

std::vector<float> random_vectors(std::size_t n, std::size_t dim, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<float> v(n * dim);
  for (float& x : v) x = gauss(rng);
  return v;
}

HnswIndex build(std::size_t n, std::size_t dim, Metric metric, std::size_t m = 8, std::uint32_t seed = 3) {
  HnswParams p;
  p.m = m;
  p.ef_construction = 40;
  HnswIndex index(dim, metric, p);
  const auto data = random_vectors(n, dim, seed);
  for (std::size_t i = 0; i < n; ++i) index.add(1000 + i, {data.data() + i * dim, dim});  // ids != node numbers
  return index;
}

std::string to_bytes(const HnswIndex& index) {
  std::ostringstream out(std::ios::binary);
  index.save(out);
  return out.str();
}

HnswIndex from_bytes(const std::string& bytes) {
  std::istringstream in(bytes, std::ios::binary);
  return HnswIndex::load(in);
}

// The test's own copy of the format's checksum and field writer, so a corrupted field can be given a valid
// checksum: that proves the later layers (field checks, invariant checker) catch it, not the checksum.
std::uint64_t fnv1a(const std::string& s, std::size_t size) {
  std::uint64_t h = 0xcbf29ce484222325ull;
  for (std::size_t i = 0; i < size; ++i) {
    h ^= static_cast<unsigned char>(s[i]);
    h *= 0x100000001b3ull;
  }
  return h;
}
void put(std::string& s, std::size_t offset, std::uint64_t value, int width) {
  for (int i = 0; i < width; ++i) s[offset + static_cast<std::size_t>(i)] = static_cast<char>(value >> (8 * i));
}
std::uint64_t get(const std::string& s, std::size_t offset, int width) {
  std::uint64_t v = 0;
  for (int i = 0; i < width; ++i) {
    v |= static_cast<std::uint64_t>(static_cast<unsigned char>(s[offset + static_cast<std::size_t>(i)])) << (8 * i);
  }
  return v;
}
void fix_checksum(std::string& s) { put(s, s.size() - 8, fnv1a(s, s.size() - 8), 8); }

// Field offsets from the layout in hnsw_index.hpp.
constexpr std::size_t kVersion = 8, kMetric = 12, kDim = 16, kDraws = 72, kCount = 80, kEntry = 88;
constexpr std::size_t kNodes = 96;  // n x (u64 id, u32 level), then the link lists
std::size_t first_list(std::size_t n) { return kNodes + 12 * n; }

// Expects load to fail with a FormatError whose message contains `part`.
void expect_rejected(const std::string& bytes, const std::string& part) {
  try {
    from_bytes(bytes);
    ADD_FAILURE() << "loaded, expected an error containing \"" << part << "\"";
  } catch (const FormatError& e) {
    EXPECT_NE(std::string(e.what()).find(part), std::string::npos) << "message: " << e.what();
  }
}

std::vector<std::vector<vsearch::SearchResult>> answers(const HnswIndex& index, std::size_t dim, std::size_t ef,
                                                        std::vector<std::size_t>* distance_counts = nullptr) {
  const auto queries = random_vectors(100, dim, 99);
  std::vector<std::vector<vsearch::SearchResult>> all;
  for (std::size_t q = 0; q < 100; ++q) {
    vsearch::SearchStats stats;
    all.push_back(index.search({queries.data() + q * dim, dim}, 10, ef, &stats));
    if (distance_counts != nullptr) distance_counts->push_back(stats.distance_computations);
  }
  return all;
}

}  // namespace

TEST(SaveLoad, RoundTripAnswersEveryQueryIdenticallyForEachMetric) {
  for (const Metric metric : {Metric::kL2, Metric::kInnerProduct, Metric::kCosine}) {
    const HnswIndex saved = build(600, 12, metric);
    const HnswIndex loaded = from_bytes(to_bytes(saved));
    EXPECT_EQ(loaded.size(), saved.size());
    EXPECT_TRUE(loaded.check().ok()) << loaded.check().summary();
    for (const std::size_t ef : {10u, 50u}) {
      std::vector<std::size_t> work_saved, work_loaded;
      EXPECT_EQ(answers(saved, 12, ef, &work_saved), answers(loaded, 12, ef, &work_loaded))
          << "metric " << static_cast<int>(metric) << " ef " << ef;
      EXPECT_EQ(work_saved, work_loaded);  // the same graph walk, step for step
    }
  }
}

TEST(SaveLoad, SavingTheLoadedIndexGivesTheSameBytes) {
  const std::string first = to_bytes(build(400, 8, Metric::kL2));
  EXPECT_EQ(to_bytes(from_bytes(first)), first);
}

TEST(SaveLoad, HeaderBytesArePinned) {
  // A round trip can't catch a writer and reader that change together (say both switch to big-endian): old files
  // would then be misread. These bytes are the format; changing them needs a new version number.
  HnswParams p;
  p.m = 4;
  HnswIndex index(3, Metric::kCosine, p);
  const std::string b = to_bytes(index);
  // clang-format off: one row per field, as in the format table
  const unsigned char expected[] = {0x89, 'V', 'S', 'H', '\r', '\n', 0x1A, '\n',  // magic
                                    1, 0, 0, 0,                                    // version
                                    2, 0, 0, 0,                                    // metric: cosine
                                    3, 0, 0, 0, 0, 0, 0, 0,                        // dim
                                    4, 0, 0, 0, 0, 0, 0, 0};                       // m
  // clang-format on
  ASSERT_GE(b.size(), sizeof expected);
  EXPECT_EQ(std::memcmp(b.data(), expected, sizeof expected), 0);
  EXPECT_EQ(b.size(), 96u + 8u);  // empty index: header and checksum only
  EXPECT_EQ(get(b, kEntry, 4), 0xFFFFFFFFu);
  EXPECT_EQ(get(b, 92, 4), 0xFFFFFFFFu);  // max level -1
  EXPECT_EQ(get(b, b.size() - 8, 8), fnv1a(b, 96));
}

TEST(SaveLoad, EmptyIndexRoundTrips) {
  const HnswIndex loaded = from_bytes(to_bytes(HnswIndex(5, Metric::kL2)));
  EXPECT_EQ(loaded.size(), 0u);
  EXPECT_TRUE(loaded.search(std::vector<float>(5, 1.0f), 3, 10).empty());
}

TEST(SaveLoad, LoadThenAddBuildsTheSameGraphAsNeverSaving) {
  // The file records how many levels were drawn; load skips that many, so the next add draws the level it would
  // have drawn without the save.
  HnswIndex kept = build(300, 8, Metric::kL2);
  HnswIndex reloaded = from_bytes(to_bytes(kept));
  const auto more = random_vectors(200, 8, 17);
  for (std::size_t i = 0; i < 200; ++i) {
    kept.add(5000 + i, {more.data() + i * 8, 8});
    reloaded.add(5000 + i, {more.data() + i * 8, 8});
  }
  EXPECT_EQ(to_bytes(reloaded), to_bytes(kept));
}

TEST(SaveLoad, FileSaveReplacesTheOldFileAndLeavesNoTemporary) {
  const auto dir = std::filesystem::temp_directory_path() / "vsearch_save_load_test";
  std::filesystem::create_directories(dir);
  const auto path = dir / "index.bin";
  build(50, 4, Metric::kL2).save(path);
  const HnswIndex bigger = build(120, 4, Metric::kL2);
  bigger.save(path);  // over an existing file
  EXPECT_FALSE(std::filesystem::exists(dir / "index.bin.tmp"));
  EXPECT_EQ(HnswIndex::load(path).size(), 120u);
  std::filesystem::remove_all(dir);
}

TEST(SaveLoad, MissingFileIsAnOpenErrorNotAFormatError) {
  const auto path = std::filesystem::temp_directory_path() / "vsearch_no_such_file.bin";
  try {
    HnswIndex::load(path);
    ADD_FAILURE() << "loaded a missing file";
  } catch (const FormatError&) {
    ADD_FAILURE() << "a missing file is not a damaged one";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("cannot open"), std::string::npos);
  }
}

TEST(SaveLoadRejects, WrongMagicIncludingATextModeCopy) {
  expect_rejected("hello, this is not an index at all, just some text that is long enough", "wrong magic");
  // What a text-mode write on Windows does: every \n becomes \r\n. The magic's lone \n exposes it at byte 0.
  std::string text_mode;
  for (const char c : to_bytes(build(20, 4, Metric::kL2))) {
    if (c == '\n') text_mode += '\r';
    text_mode += c;
  }
  expect_rejected(text_mode, "wrong magic");
  expect_rejected("", "file ends early at byte 0 while reading the magic number");
}

TEST(SaveLoadRejects, UnknownVersion) {
  std::string b = to_bytes(build(20, 4, Metric::kL2));
  put(b, kVersion, 2, 4);
  fix_checksum(b);
  expect_rejected(b, "format version 2 is not supported (this build reads 1)");
}

TEST(SaveLoadRejects, EveryTruncation) {
  const std::string b = to_bytes(build(40, 4, Metric::kL2));
  for (std::size_t len = 0; len < b.size(); ++len) {
    EXPECT_THROW(from_bytes(b.substr(0, len)), FormatError) << "length " << len << " of " << b.size();
  }
}

TEST(SaveLoadRejects, AnySingleDamagedByte) {
  const std::string good = to_bytes(build(40, 4, Metric::kL2));
  for (std::size_t i = 0; i < good.size(); ++i) {
    std::string b = good;
    b[i] = static_cast<char>(b[i] ^ 0x10);
    EXPECT_THROW(from_bytes(b), FormatError) << "byte " << i << " of " << good.size();
  }
}

TEST(SaveLoadRejects, ExtraBytesAfterTheEnd) {
  std::string b = to_bytes(build(20, 4, Metric::kL2));
  b += std::string(12, '\0');
  // The checksum is read from where it belongs, and the 12 bytes after it are refused.
  expect_rejected(b, "12 unexpected bytes after the end");
}

TEST(SaveLoadRejects, HugeCountBeforeAllocatingAnything) {
  std::string b = to_bytes(build(20, 4, Metric::kL2));
  put(b, kCount, std::uint64_t{1} << 31, 8);  // 2 billion vectors claimed by a ~2 KB file
  fix_checksum(b);
  expect_rejected(b, "more than the");
  std::string d = to_bytes(build(20, 4, Metric::kL2));
  put(d, kDim, std::uint64_t{1} << 60, 8);
  fix_checksum(d);
  expect_rejected(d, "more than the");
}

TEST(SaveLoadRejects, BadHeaderValues) {
  const std::string good = to_bytes(build(20, 4, Metric::kL2));
  std::string b = good;
  put(b, kMetric, 7, 4);
  fix_checksum(b);
  expect_rejected(b, "unknown metric code 7");
  b = good;
  put(b, 24, 1, 8);  // m = 1
  fix_checksum(b);
  expect_rejected(b, "invalid header: m must be at least 2");
  b = good;
  put(b, kDraws, 21, 8);  // more level draws than nodes
  fix_checksum(b);
  expect_rejected(b, "21 level draws for 20 nodes");
  b = good;
  put(b, kEntry, 3, 4);
  fix_checksum(b);
  expect_rejected(b, "header says entry point 3");
}

TEST(SaveLoadRejects, TooManyLinksInAList) {
  std::string b = to_bytes(build(20, 4, Metric::kL2));  // m = 8: layer-0 cap 16
  put(b, first_list(20), 17, 4);
  fix_checksum(b);
  expect_rejected(b, "links of node 0 on layer 0: 17 links, cap is 16");
}

TEST(SaveLoadRejects, BadVectors) {
  std::string b = to_bytes(build(20, 4, Metric::kL2));
  put(b, b.size() - 8 - 4, 0x7FC00000u, 4);  // the last float becomes NaN
  fix_checksum(b);
  expect_rejected(b, "vector of node 19 has a non-finite value");
  std::string c = to_bytes(build(20, 4, Metric::kCosine));
  put(c, c.size() - 8 - 4, 0x40000000u, 4);  // 2.0: no longer length 1
  fix_checksum(c);
  expect_rejected(c, "cosine vector of node 19 is not normalised");
}

// The next three have valid checksums and well-formed fields: only the invariant checker stands between them and
// a wrong index. This is what a buggy writer (or a future version) could produce.
TEST(SaveLoadRejects, LinkToANodeThatDoesNotExistFailsRule4) {
  std::string b = to_bytes(build(20, 4, Metric::kL2));
  ASSERT_GT(get(b, first_list(20), 4), 0u);
  put(b, first_list(20) + 4, 9999, 4);  // node 0's first layer-0 link
  fix_checksum(b);
  expect_rejected(b, "graph fails the invariant check");
  expect_rejected(b, "link to node 9999, which doesn't exist");
}

TEST(SaveLoadRejects, SelfLinkFailsRule2) {
  std::string b = to_bytes(build(20, 4, Metric::kL2));
  put(b, first_list(20) + 4, 0, 4);  // node 0 links to itself
  fix_checksum(b);
  expect_rejected(b, "graph fails the invariant check");
  expect_rejected(b, "links to itself");
}

TEST(SaveLoadRejects, DuplicateIdFailsRule8) {
  // Rule 8 (the index's tables agree) had no test until now: building through add() can never break it, but a
  // file can. Node 1 gets node 0's id; the id map keeps one entry, so it has 19 entries for 20 live nodes.
  std::string b = to_bytes(build(20, 4, Metric::kL2));
  put(b, kNodes + 12, get(b, kNodes, 8), 8);
  fix_checksum(b);
  expect_rejected(b, "id map has 19 entries for 20 live nodes");
  expect_rejected(b, "node 1: id 1000 doesn't map back to it");
}
