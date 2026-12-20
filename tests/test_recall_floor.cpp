// Recall regression floor: search quality, not just structure. A change can keep every graph invariant and still
// make search worse (efSearch ignored, links trimmed short, a heuristic that drops good neighbours); only measuring
// recall catches that. The data is generated here, bit-identical on every toolchain (see ClusteredData), so the
// floors hold on GCC, Clang and MSVC alike and no download is needed.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/recall.hpp"

namespace {

// Clustered data from raw std::mt19937_64 output (fully specified by the standard), computed in integers and
// converted to float once at the end, so every toolchain produces the same bits:
//  * not std::normal_distribution / uniform_real_distribution: their algorithms are implementation-defined, so the
//    same seed gives different numbers on libstdc++ and MSVC;
//  * not std::log / std::cos (Box-Muller): the C library may round them differently;
//  * not float arithmetic: a compiler may fuse a * b + c into one FMA instruction, which rounds once instead of
//    twice. GitHub's GCC 15.2 targets FMA by default, and the first, float version of this generator gave it
//    different data than GCC 15.2 in WSL, Clang 21 and MSVC (reproduced with -march=x86-64-v3; gone with
//    -ffp-contract=off). Integers have no rounding to fuse; the final int -> float conversion and the scaling by a
//    power of two are exact or correctly rounded everywhere.
// Values are fixed-point with 24 fraction bits. A normal-like value is the sum of 12 uniforms minus 6 (Irwin-Hall:
// mean 0, variance 1).
class ClusteredData {
 public:
  explicit ClusteredData(std::uint64_t seed) : rng_(seed) {}

  static constexpr std::int64_t kOne = std::int64_t{1} << 24;

  std::int64_t uniform() { return static_cast<std::int64_t>(rng_() >> 40); }  // [0, 1) in fixed point
  std::int64_t normal() {
    std::int64_t sum = 0;
    for (int i = 0; i < 12; ++i) sum += uniform();
    return sum - 6 * kOne;
  }
  static float to_float(std::int64_t fixed) {
    return static_cast<float>(fixed) * (1.0f / static_cast<float>(kOne));  // a power of two: exact
  }
  // `count` rows of `dim` floats: each row a random centre plus spread_num / spread_den times normal noise per
  // coordinate (integer division truncates the same way everywhere).
  std::vector<float> rows(std::size_t count, std::size_t dim, const std::vector<std::int64_t>& centres,
                          std::int64_t spread_num, std::int64_t spread_den) {
    const std::size_t clusters = centres.size() / dim;
    std::vector<float> out(count * dim);
    for (std::size_t r = 0; r < count; ++r) {
      const std::size_t c = static_cast<std::size_t>(rng_() % clusters);
      for (std::size_t j = 0; j < dim; ++j) {
        out[r * dim + j] = to_float(centres[c * dim + j] + normal() * spread_num / spread_den);
      }
    }
    return out;
  }
  std::vector<std::int64_t> centres(std::size_t clusters, std::size_t dim) {  // uniform in [-1, 1)^dim, fixed point
    std::vector<std::int64_t> out(clusters * dim);
    for (std::int64_t& x : out) x = 2 * uniform() - kOne;
    return out;
  }

 private:
  std::mt19937_64 rng_;
};

constexpr std::size_t kDim = 32, kBase = 4000, kQueries = 200, kClusters = 40, kK = 10;
constexpr std::int64_t kSpreadNum = 7,
                       kSpreadDen = 10;  // clusters overlap: neighbours often lie in the next cluster, so recall < 1

struct Dataset {
  std::vector<float> base, queries;
  vsearch::IntMatrix truth;
};

Dataset make_dataset(std::uint64_t seed) {
  ClusteredData gen(seed);
  const auto centres = gen.centres(kClusters, kDim);
  Dataset d;
  d.base = gen.rows(kBase, kDim, centres, kSpreadNum, kSpreadDen);  // base first, then queries: one stream
  d.queries = gen.rows(kQueries, kDim, centres, kSpreadNum, kSpreadDen);
  vsearch::BruteForceIndex exact(kDim, vsearch::Metric::kL2);
  for (std::size_t i = 0; i < kBase; ++i) exact.add(i, {d.base.data() + i * kDim, kDim});
  d.truth = {.rows = kQueries, .dim = kK, .values = {}};
  for (std::size_t q = 0; q < kQueries; ++q) {
    for (const auto& hit : exact.search({d.queries.data() + q * kDim, kDim}, kK)) {
      d.truth.values.push_back(static_cast<std::int32_t>(hit.id));
    }
  }
  return d;
}

vsearch::HnswIndex build(const Dataset& d, std::uint64_t seed) {
  vsearch::HnswIndex index(kDim, vsearch::Metric::kL2, {.m = 12, .ef_construction = 100, .seed = seed});
  for (std::size_t i = 0; i < kBase; ++i) index.add(i, {d.base.data() + i * kDim, kDim});
  return index;
}

double recall(const vsearch::HnswIndex& index, const Dataset& d, std::size_t ef) {
  std::vector<std::vector<vsearch::SearchResult>> results;
  for (std::size_t q = 0; q < kQueries; ++q)
    results.push_back(index.search({d.queries.data() + q * kDim, kDim}, kK, ef));
  return vsearch::mean_recall_at_k(results, d.truth, kK);
}

}  // namespace

// Prints recall for several index and data seeds: the spread a healthy graph shows, which the margin must exceed.
// Run with --gtest_also_run_disabled_tests --gtest_filter='RecallFloor.DISABLED_*' when re-measuring.
TEST(RecallFloor, DISABLED_SeedSweep) {
  for (const std::uint64_t data_seed : {7u, 8u, 9u}) {
    const Dataset d = make_dataset(data_seed);
    for (const std::uint64_t index_seed : {42u, 1u, 2u, 3u, 4u}) {
      const auto index = build(d, index_seed);
      std::cout << "data " << data_seed << " index " << index_seed;
      for (const std::size_t ef : {10u, 16u, 24u, 40u}) std::cout << "  ef " << ef << " " << recall(index, d, ef);
      std::cout << "\n";
    }
  }
}

namespace {

std::uint64_t fnv1a(const std::vector<float>& values) {  // over the IEEE bits, so any last-bit difference shows
  std::uint64_t h = 1469598103934665603ULL;
  for (const float v : values) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    for (int b = 0; b < 4; ++b) {
      h ^= (bits >> (8 * b)) & 0xFFu;
      h *= 1099511628211ULL;
    }
  }
  return h;
}

}  // namespace

// The data is the same bits on every toolchain: then any recall difference between GCC, Clang and MSVC comes from
// the index code, not from the test's input. (The checksum was recorded from the first run, GCC 15.2.)
TEST(RecallFloor, TheGeneratedDataIsBitIdenticalEverywhere) {
  const Dataset d = make_dataset(7);
  EXPECT_EQ(fnv1a(d.base), 0xda22119d480be64aULL) << std::hex << fnv1a(d.base);
  EXPECT_EQ(fnv1a(d.queries), 0x19c8eb79f008fee7ULL) << std::hex << fnv1a(d.queries);
}

// Floors, not exact values: a legitimate change (or a last-bit difference in level drawing between C libraries)
// may move recall a little; a real regression moves it more. Measured with GCC 15.2 (data seed 7, index seed 42):
// ef 10: 0.8505, ef 24: 0.9560, ef 40: 0.9820. The margin follows the spread a healthy graph shows at each ef:
// index seeds 1-4 on the same data land at most 0.0135 / 0.004 / 0.002 below seed 42 at ef 10 / 24 / 40, so the
// margins are about twice that: 0.025 / 0.008 / 0.005. A flat 0.02 let a real regression through (over-full lists
// trimmed to half the cap: 0.943 at ef 24); planted regressions and their numbers are in ADR 0021. Re-measure with
// DISABLED_SeedSweep before moving a floor, and say why in the commit.
TEST(RecallFloor, RecallStaysAboveTheMeasuredFloor) {
  struct Point {
    std::size_t ef;
    double measured, margin;
  };
  const Dataset d = make_dataset(7);
  const auto index = build(d, 42);
  ASSERT_TRUE(index.check().ok());
  for (const Point p : {Point{10, 0.8505, 0.025}, Point{24, 0.9560, 0.008}, Point{40, 0.9820, 0.005}}) {
    const double r = recall(index, d, p.ef);
    std::cout << "[ info ] recall@10 at ef " << p.ef << ": " << r << " (measured " << p.measured << ", floor "
              << p.measured - p.margin << ")\n";
    EXPECT_GE(r, p.measured - p.margin) << "ef " << p.ef;
  }
}

// More beam, more recall: a search that ignores ef shows a flat curve.
TEST(RecallFloor, RecallRisesWithEf) {
  const Dataset d = make_dataset(7);
  const auto index = build(d, 42);
  EXPECT_LT(recall(index, d, 10) + 0.05, recall(index, d, 40));
}
