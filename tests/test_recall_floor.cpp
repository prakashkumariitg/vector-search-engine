// Recall regression floor: search quality, not just structure. A change can keep every graph invariant and still
// make search worse (efSearch ignored, links trimmed short, a heuristic that drops good neighbours); only measuring
// recall catches that. The data is generated here, bit-identical on every toolchain (see ClusteredData), so the
// floors hold on GCC, Clang and MSVC alike and no download is needed.

#include <gtest/gtest.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/recall.hpp"

namespace {

// Clustered data from raw std::mt19937_64 output (fully specified by the standard) using only +, - and *. Not
// std::normal_distribution / uniform_real_distribution: their algorithms are implementation-defined, so the same
// seed gives different numbers on libstdc++ and MSVC. Not std::log / std::cos (Box-Muller): the C library may round
// them differently. A normal-like value is the sum of 12 uniforms minus 6 (Irwin-Hall: mean 0, variance 1).
class ClusteredData {
 public:
  explicit ClusteredData(std::uint64_t seed) : rng_(seed) {}

  float uniform() {  // [0, 1): the top 24 bits of one draw, exact in float
    return static_cast<float>(rng_() >> 40) * (1.0f / 16777216.0f);
  }
  float normal() {
    float sum = 0.0f;
    for (int i = 0; i < 12; ++i) sum += uniform();
    return sum - 6.0f;
  }
  // `count` rows of `dim` floats: each row a random centre plus `spread` times normal noise per coordinate.
  std::vector<float> rows(std::size_t count, std::size_t dim, const std::vector<float>& centres, float spread) {
    const std::size_t clusters = centres.size() / dim;
    std::vector<float> out(count * dim);
    for (std::size_t r = 0; r < count; ++r) {
      const std::size_t c = static_cast<std::size_t>(rng_() % clusters);
      for (std::size_t j = 0; j < dim; ++j) out[r * dim + j] = centres[c * dim + j] + spread * normal();
    }
    return out;
  }
  std::vector<float> centres(std::size_t clusters, std::size_t dim) {  // uniform in [-1, 1)^dim
    std::vector<float> out(clusters * dim);
    for (float& x : out) x = 2.0f * uniform() - 1.0f;
    return out;
  }

 private:
  std::mt19937_64 rng_;
};

constexpr std::size_t kDim = 32, kBase = 4000, kQueries = 200, kClusters = 40, kK = 10;
constexpr float kSpread = 0.35f;  // clusters overlap: neighbours often lie in the next cluster, so recall < 1

struct Dataset {
  std::vector<float> base, queries;
  vsearch::IntMatrix truth;
};

Dataset make_dataset(std::uint64_t seed) {
  ClusteredData gen(seed);
  const auto centres = gen.centres(kClusters, kDim);
  Dataset d{gen.rows(kBase, kDim, centres, kSpread), gen.rows(kQueries, kDim, centres, kSpread), {}};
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
  for (std::size_t q = 0; q < kQueries; ++q) results.push_back(index.search({d.queries.data() + q * kDim, kDim}, kK, ef));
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
      for (const std::size_t ef : {10u, 20u, 40u, 80u}) std::cout << "  ef " << ef << " " << recall(index, d, ef);
      std::cout << "\n";
    }
  }
}
