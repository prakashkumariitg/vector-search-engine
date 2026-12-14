#include "vsearch/brute_force_index.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <string>

#include "vsearch/distance.hpp"

namespace vsearch {

namespace {

// "a is a better hit than b": closer, or as close with a smaller id.
bool closer(const SearchResult& a, const SearchResult& b) {
  if (a.distance != b.distance) return a.distance < b.distance;
  return a.id < b.id;
}

void check_vector(std::span<const float> v, std::size_t dim, const char* what) {
  if (v.size() != dim) {
    throw std::invalid_argument(std::string(what) + " has " + std::to_string(v.size()) +
                                " values, the index has dimension " + std::to_string(dim));
  }
  if (!std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); })) {
    throw std::invalid_argument(std::string(what) + " contains NaN or infinity");
  }
}

}  // namespace

BruteForceIndex::BruteForceIndex(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
  if (dim == 0) throw std::invalid_argument("dimension must be at least 1");
}

void BruteForceIndex::add(VectorId id, std::span<const float> vector) {
  check_vector(vector, dim_, "vector");
  if (row_of_.contains(id)) {
    throw std::invalid_argument("id " + std::to_string(id) + " is already in the index");
  }
  row_of_.emplace(id, ids_.size());
  ids_.push_back(id);
  data_.insert(data_.end(), vector.begin(), vector.end());
}

float BruteForceIndex::distance(std::span<const float> query, std::size_t row) const {
  const std::span<const float> stored(data_.data() + row * dim_, dim_);
  switch (metric_) {
    case Metric::kL2:
      return l2_squared(query, stored);
    case Metric::kInnerProduct:
      return -inner_product(query, stored);
  }
  return 0.0f;  // unreachable; keeps every compiler quiet
}

std::vector<SearchResult> BruteForceIndex::search(std::span<const float> query, std::size_t k) const {
  check_vector(query, dim_, "query");
  k = std::min(k, size());
  if (k == 0) return {};

  // Max-heap of the k best so far, worst on top: O(n log k) instead of sorting all n.
  std::priority_queue<SearchResult, std::vector<SearchResult>, decltype(&closer)> best(&closer);
  for (std::size_t row = 0; row < ids_.size(); ++row) {
    const SearchResult hit{ids_[row], distance(query, row)};
    if (best.size() < k) {
      best.push(hit);
    } else if (closer(hit, best.top())) {
      best.pop();
      best.push(hit);
    }
  }

  std::vector<SearchResult> results(best.size());
  for (auto it = results.rbegin(); it != results.rend(); ++it) {  // heap pops worst first
    *it = best.top();
    best.pop();
  }
  return results;
}

}  // namespace vsearch
