#include "vsearch/brute_force_index.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <string>

#include "check_vector.hpp"
#include "vsearch/distance.hpp"

namespace vsearch {


BruteForceIndex::BruteForceIndex(std::size_t dim, Metric metric) : dim_(dim), metric_(metric) {
  if (dim == 0) throw std::invalid_argument("dimension must be at least 1");
}

void BruteForceIndex::add(VectorId id, std::span<const float> input) {
  std::vector<float> buffer;
  const std::span<const float> vector = detail::prepare(input, dim_, metric_, "vector", buffer);
  if (row_of_.contains(id)) {
    throw std::invalid_argument("id " + std::to_string(id) + " is already in the index");
  }
  row_of_.emplace(id, ids_.size());
  ids_.push_back(id);
  data_.insert(data_.end(), vector.begin(), vector.end());
}

float BruteForceIndex::distance(std::span<const float> query, std::size_t row) const {
  const std::span<const float> stored(data_.data() + row * dim_, dim_);
  return metric_distance(metric_, query, stored);
}

std::vector<SearchResult> BruteForceIndex::search(std::span<const float> input, std::size_t k) const {
  std::vector<float> buffer;
  const std::span<const float> query = detail::prepare(input, dim_, metric_, "query", buffer);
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
