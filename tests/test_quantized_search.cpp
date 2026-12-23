// HNSW search on int8 codes with re-ranking (B8, ADR 0031). The tests pin: the code distance is bit-identical to
// l2_squared on the decoded vector in both kernels; on data that quantizes losslessly quantized search equals float
// search exactly; re-ranked results carry exact float distances, codes-only results carry code distances (halved for
// cosine); recall stays close to float search; vectors added later are encoded (and clamping counted); bad use is
// rejected; memory, search_many and save / load behave.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <vector>

#include "vsearch/distance.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/scalar_quantizer.hpp"

using vsearch::HnswIndex;
using vsearch::Metric;
using vsearch::ScalarQuantizer;
using vsearch::SearchResult;

namespace {

std::vector<float> clustered(std::size_t n, std::size_t dim, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> centres(10 * dim);
  for (float& x : centres) x = normal(rng);
  std::uniform_int_distribution<std::size_t> pick(0, 9);
  std::vector<float> rows(n * dim);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t c = pick(rng);
    for (std::size_t d = 0; d < dim; ++d) rows[i * dim + d] = centres[c * dim + d] + 0.5f * normal(rng);
  }
  return rows;
}

HnswIndex build(const std::vector<float>& rows, std::size_t dim, Metric metric = Metric::kL2) {
  HnswIndex index(dim, metric, {.m = 8, .ef_construction = 64});
  for (std::size_t i = 0; i < rows.size() / dim; ++i) index.add(i, {rows.data() + i * dim, dim});
  return index;
}

std::span<const float> row(const std::vector<float>& rows, std::size_t i, std::size_t dim) {
  return {rows.data() + i * dim, dim};
}

// The exact top k by brute force (L2), as a set of ids.
std::set<std::uint64_t> truth(const std::vector<float>& rows, std::span<const float> q, std::size_t dim,
                              std::size_t k) {
  std::vector<SearchResult> all;
  for (std::size_t i = 0; i < rows.size() / dim; ++i) all.push_back({i, vsearch::l2_squared(q, row(rows, i, dim))});
  std::sort(all.begin(), all.end(), vsearch::closer);
  std::set<std::uint64_t> ids;
  for (std::size_t i = 0; i < k; ++i) ids.insert(all[i].id);
  return ids;
}

}  // namespace

TEST(QuantizedSearch, CodeDistanceIsBitIdenticalToTheDistanceToTheDecodedVectorInEveryKernel) {
  const vsearch::Kernel before = vsearch::active_kernel();
  std::vector<vsearch::Kernel> kernels = {vsearch::Kernel::kScalar};
  if (vsearch::best_kernel() == vsearch::Kernel::kAvx2) kernels.push_back(vsearch::Kernel::kAvx2);
  for (const std::size_t dim : {1u, 7u, 32u, 33u, 100u, 128u}) {
    const std::vector<float> rows = clustered(50, dim, 2);
    const ScalarQuantizer q = ScalarQuantizer::train(rows, dim);
    const std::vector<float> queries = clustered(5, dim, 3);
    std::vector<std::uint8_t> code(dim);
    std::vector<float> decoded(dim);
    std::vector<float> first;  // the first kernel's results, to compare the others with
    for (const vsearch::Kernel kernel : kernels) {
      vsearch::set_kernel(kernel);
      std::size_t at = 0;
      for (std::size_t i = 0; i < 50; ++i) {
        q.encode(row(rows, i, dim), code);
        q.decode(code, decoded);
        for (std::size_t j = 0; j < 5; ++j) {
          const float d = q.l2_squared(row(queries, j, dim), code);
          ASSERT_EQ(d, vsearch::l2_squared(row(queries, j, dim), decoded)) << "dim " << dim;
          if (kernel == kernels.front()) {
            first.push_back(d);
          } else {
            ASSERT_EQ(d, first[at]) << "dim " << dim << ": kernels differ";
          }
          ++at;
        }
      }
    }
  }
  vsearch::set_kernel(before);
}

TEST(QuantizedSearch, OnLosslessDataItEqualsFloatSearchExactly) {
  // Whole numbers with every dimension spanning 0..255: the step is exactly 1, so the codes are the vectors.
  const std::size_t dim = 16, n = 600;
  std::mt19937 rng(9);
  std::uniform_int_distribution<int> value(0, 255);
  std::vector<float> rows(n * dim);
  for (float& x : rows) x = static_cast<float>(value(rng));
  for (std::size_t d = 0; d < dim; ++d) rows[d] = 0.0f, rows[dim + d] = 255.0f;  // pin each range to 0..255
  HnswIndex plain = build(rows, dim);
  HnswIndex quantized = build(rows, dim);
  quantized.quantize();
  ASSERT_EQ(quantized.quantization_clamped(), 0u);
  for (std::size_t j = 0; j < 30; ++j) {
    const auto q = row(rows, j * 7 + 3, dim);
    const auto a = plain.search(q, 10, 40);
    const auto b = quantized.search(q, 10, 40);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      EXPECT_EQ(a[i].id, b[i].id) << "query " << j << " rank " << i;
      EXPECT_EQ(a[i].distance, b[i].distance) << "query " << j << " rank " << i;
    }
  }
}

TEST(QuantizedSearch, ReRankedResultsCarryExactDistancesAndCodesOnlyCarryCodeDistances) {
  const std::size_t dim = 24;
  for (const Metric metric : {Metric::kL2, Metric::kCosine}) {
    const std::vector<float> rows = clustered(800, dim, 5);
    HnswIndex index = build(rows, dim, metric);
    index.quantize();
    const std::vector<float> queries = clustered(20, dim, 6);
    for (std::size_t j = 0; j < 20; ++j) {
      const auto q = row(queries, j, dim);
      std::vector<float> unit(q.begin(), q.end());  // what the index compares for cosine: the normalised query
      if (metric == Metric::kCosine) {
        float s = 0.0f;
        for (const float x : unit) s += x * x;
        for (float& x : unit) x /= std::sqrt(s);
      }
      index.set_rerank(40);
      auto r = index.search(q, 10, 40);
      ASSERT_EQ(r.size(), 10u);
      ASSERT_TRUE(std::is_sorted(r.begin(), r.end(), vsearch::closer));
      for (const SearchResult& x : r) {
        HnswIndex single(dim, metric);  // the stored (normalised for cosine) vector, measured exactly
        single.add(0, row(rows, x.id, dim));
        EXPECT_FLOAT_EQ(x.distance, single.search(q, 1, 1)[0].distance);
      }
      index.set_rerank(3);  // fewer than k: still k results, the first k of the beam re-measured
      r = index.search(q, 10, 40);
      ASSERT_EQ(r.size(), 10u);
      ASSERT_TRUE(std::is_sorted(r.begin(), r.end(), vsearch::closer));
      index.set_rerank(0);
      r = index.search(q, 10, 40);
      ASSERT_EQ(r.size(), 10u);
      ASSERT_TRUE(std::is_sorted(r.begin(), r.end(), vsearch::closer));
      // The code distances: the index's own code is the stored vector encoded, so encoding it here gives the same.
      std::vector<std::uint8_t> code(dim);
      for (const SearchResult& x : r) {
        std::vector<float> stored(row(rows, x.id, dim).begin(), row(rows, x.id, dim).end());
        if (metric == Metric::kCosine) {
          float s = 0.0f;
          for (const float v : stored) s += v * v;
          for (float& v : stored) v /= std::sqrt(s);
        }
        index.quantizer().encode(stored, code);
        const float d = index.quantizer().l2_squared(unit, code);
        EXPECT_FLOAT_EQ(x.distance, metric == Metric::kCosine ? 0.5f * d : d);
      }
    }
  }
}

TEST(QuantizedSearch, RecallStaysCloseToFloatSearch) {
  const std::size_t dim = 32;
  const std::vector<float> rows = clustered(3000, dim, 11);
  HnswIndex index = build(rows, dim);
  const std::vector<float> queries = clustered(100, dim, 12);
  auto recall = [&] {
    double hits = 0;
    for (std::size_t j = 0; j < 100; ++j) {
      const auto t = truth(rows, row(queries, j, dim), dim, 10);
      for (const SearchResult& r : index.search(row(queries, j, dim), 10, 64)) hits += t.contains(r.id);
    }
    return hits / 1000.0;
  };
  const double plain = recall();
  index.quantize();
  index.set_rerank(64);
  const double reranked = recall();
  index.set_rerank(0);
  const double codes_only = recall();
  EXPECT_GE(reranked, plain - 0.01) << plain;
  EXPECT_GE(codes_only, plain - 0.05) << plain;
  EXPECT_GE(reranked, codes_only);
}

TEST(QuantizedSearch, VectorsAddedLaterAreEncodedAndClampingIsCounted) {
  const std::size_t dim = 8;
  const std::vector<float> rows = clustered(300, dim, 21);
  HnswIndex index = build(rows, dim);
  index.quantize();
  EXPECT_EQ(index.quantization_clamped(), 0u);
  index.set_rerank(20);
  const std::vector<float> more = clustered(100, dim, 22);
  index.add(1000, row(more, 0, dim));
  std::vector<std::uint64_t> ids;
  for (std::size_t i = 1; i < 100; ++i) ids.push_back(1000 + i);
  index.add_many(ids, std::span(more).subspan(dim), 2);
  EXPECT_TRUE(index.check().ok()) << index.check().summary();
  for (std::size_t i = 0; i < 100; ++i) EXPECT_EQ(index.search(row(more, i, dim), 1, 20)[0].id, 1000 + i);
  // (The new vectors come from other cluster centres, so some of their values are already outside the range.)
  const std::size_t clamped_before = index.quantization_clamped();
  std::vector<float> far(dim, 1000.0f);
  index.add(5000, far);
  EXPECT_EQ(index.quantization_clamped() - clamped_before, dim);  // every value beyond the trained range
  EXPECT_EQ(index.search(far, 1, 20)[0].id, 5000u);               // re-ranking with floats still finds it exactly
}

TEST(QuantizedSearch, ManyQueriesAtOnceGiveTheSameAnswers) {
  const std::size_t dim = 16;
  const std::vector<float> rows = clustered(1000, dim, 31);
  HnswIndex index = build(rows, dim);
  index.quantize();
  for (const std::size_t r : {0u, 30u}) {
    index.set_rerank(r);
    const std::vector<float> queries = clustered(64, dim, 32);
    const auto all = index.search_many(queries, 5, 30, 4);
    for (std::size_t j = 0; j < 64; ++j) {
      const auto one = index.search(row(queries, j, dim), 5, 30);
      ASSERT_EQ(all[j].size(), one.size());
      for (std::size_t i = 0; i < one.size(); ++i) {
        EXPECT_EQ(all[j][i].id, one[i].id);
        EXPECT_EQ(all[j][i].distance, one[i].distance);
      }
    }
  }
}

TEST(QuantizedSearch, MemoryCountsTheCodesAndQuantizationIsNotSaved) {
  const std::size_t dim = 16;
  const std::vector<float> rows = clustered(500, dim, 41);
  HnswIndex index = build(rows, dim);
  EXPECT_EQ(index.memory().code_bytes, 0u);
  index.quantize();
  EXPECT_GE(index.memory().code_bytes, 500 * dim);
  EXPECT_LT(index.memory().code_bytes, index.memory().vector_bytes);
  index.set_rerank(30);
  const auto before = index.search(row(rows, 7, dim), 5, 30);

  std::stringstream file;
  index.save(file);
  HnswIndex loaded = HnswIndex::load(file);
  EXPECT_FALSE(loaded.quantized());  // not saved: re-run quantize() after load (ADR 0031)
  loaded.quantize();                 // trains on the same vectors: the same quantizer, the same answers
  loaded.set_rerank(30);
  const auto after = loaded.search(row(rows, 7, dim), 5, 30);
  ASSERT_EQ(before.size(), after.size());
  for (std::size_t i = 0; i < before.size(); ++i) EXPECT_EQ(before[i].id, after[i].id);
}

TEST(QuantizedSearch, RejectsInnerProductAndAnEmptyIndex) {
  HnswIndex ip(4, Metric::kInnerProduct);
  ip.add(0, std::vector<float>{1, 2, 3, 4});
  EXPECT_THROW(ip.quantize(), std::invalid_argument);
  EXPECT_FALSE(ip.quantized());
  HnswIndex empty(4, Metric::kL2);
  EXPECT_THROW(empty.quantize(), std::logic_error);
  EXPECT_THROW((void)empty.quantizer(), std::bad_optional_access);
}

TEST(QuantizedSearch, DroppingTheFloatsKeepsCodeAnswersFreesMemoryAndMakesTheIndexSearchOnly) {
  const std::size_t dim = 16;
  const std::vector<float> rows = clustered(600, dim, 51);
  HnswIndex index = build(rows, dim);
  EXPECT_THROW(index.drop_float_vectors(), std::logic_error);  // quantize() first
  index.quantize();
  const std::vector<float> queries = clustered(30, dim, 52);
  std::vector<std::vector<SearchResult>> before;
  for (std::size_t j = 0; j < 30; ++j) before.push_back(index.search(row(queries, j, dim), 10, 40));  // rerank 0
  const std::size_t vector_bytes = index.memory().vector_bytes;
  index.set_rerank(20);

  index.drop_float_vectors();
  EXPECT_FALSE(index.has_float_vectors());
  EXPECT_EQ(index.rerank(), 0u);  // nothing left to re-rank with
  EXPECT_EQ(index.memory().vector_bytes, 0u);
  EXPECT_GE(vector_bytes, 600 * dim * sizeof(float));
  EXPECT_TRUE(index.check().ok()) << index.check().summary();
  for (std::size_t j = 0; j < 30; ++j) {  // the same walk on the same codes: the same answers
    const auto after = index.search(row(queries, j, dim), 10, 40);
    ASSERT_EQ(after.size(), before[j].size());
    for (std::size_t i = 0; i < after.size(); ++i) {
      EXPECT_EQ(after[i].id, before[j][i].id);
      EXPECT_EQ(after[i].distance, before[j][i].distance);
    }
  }
  const auto many = index.search_many(queries, 10, 40, 3);
  EXPECT_EQ(many[5][0].id, before[5][0].id);

  EXPECT_THROW(index.set_rerank(5), std::logic_error);
  index.set_rerank(0);  // zero is still fine
  EXPECT_THROW(index.add(9999, row(rows, 0, dim)), std::logic_error);
  EXPECT_THROW(index.add_with_level(9999, row(rows, 0, dim), 0), std::logic_error);
  const std::vector<std::uint64_t> ids{9999};
  EXPECT_THROW(index.add_many(ids, row(rows, 0, dim), 1), std::logic_error);
  std::stringstream file;
  EXPECT_THROW(index.save(file), std::logic_error);
  EXPECT_THROW(index.quantize(), std::logic_error);  // retraining needs the floats
  const std::filesystem::path path = std::filesystem::temp_directory_path() / "vsearch_dropped_floats.vsidx";
  std::filesystem::path tmp = path;
  tmp += ".tmp";
  std::filesystem::remove(tmp);
  EXPECT_THROW(index.save(path), std::logic_error);
  EXPECT_FALSE(std::filesystem::exists(tmp));  // refused before any file was created
  EXPECT_FALSE(std::filesystem::exists(path));
  EXPECT_EQ(index.size(), 600u);
  EXPECT_TRUE(index.check().ok());
}
