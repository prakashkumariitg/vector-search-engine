#pragma once

#include <cstddef>
#include <span>
#include <unordered_map>
#include <vector>

#include "vsearch/types.hpp"

namespace vsearch {

// Exact k-nearest-neighbour search by scanning every vector. O(n * dim) per query.
// It is the ground truth that approximate indexes (HNSW) are measured against.
class BruteForceIndex {
 public:
  // Throws std::invalid_argument if dim is 0.
  BruteForceIndex(std::size_t dim, Metric metric);

  // Copies the vector in. Throws std::invalid_argument if the length is not dim(), a value is NaN or
  // infinite, or the id is already in the index.
  void add(VectorId id, std::span<const float> vector);

  // The min(k, size()) closest vectors, closest first. Equal distances are ordered by id, so the
  // result is deterministic. Throws std::invalid_argument for a bad query (wrong length, NaN, inf).
  std::vector<SearchResult> search(std::span<const float> query, std::size_t k) const;

  std::size_t dim() const { return dim_; }
  Metric metric() const { return metric_; }
  std::size_t size() const { return ids_.size(); }
  bool contains(VectorId id) const { return row_of_.contains(id); }

 private:
  float distance(std::span<const float> query, std::size_t row) const;

  std::size_t dim_;
  Metric metric_;
  std::vector<float> data_;  // row-major, one row of dim_ floats per vector: one scan over contiguous memory
  std::vector<VectorId> ids_;
  std::unordered_map<VectorId, std::size_t> row_of_;
};

}  // namespace vsearch
