#include "vsearch/recall.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace vsearch {

double recall_at_k(std::span<const VectorId> found, std::span<const std::int32_t> truth, std::size_t k) {
  if (k == 0) throw std::invalid_argument("k must be at least 1");
  if (k > truth.size()) {
    throw std::invalid_argument("k = " + std::to_string(k) + " but the ground truth has only " +
                                std::to_string(truth.size()) + " ids per query");
  }
  std::unordered_set<VectorId> wanted;
  for (std::size_t i = 0; i < k; ++i) wanted.insert(static_cast<VectorId>(truth[i]));

  std::size_t hits = 0;
  const std::size_t n = std::min(k, found.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (wanted.erase(found[i]) == 1) ++hits;  // erase: a repeated id can't count twice
  }
  return static_cast<double>(hits) / static_cast<double>(k);
}

double mean_recall_at_k(const std::vector<std::vector<SearchResult>>& results, const IntMatrix& truth,
                        std::size_t k) {
  if (results.size() != truth.rows) {
    throw std::invalid_argument(std::to_string(results.size()) + " results but " +
                                std::to_string(truth.rows) + " ground-truth rows");
  }
  if (results.empty()) throw std::invalid_argument("no queries");
  double sum = 0.0;
  std::vector<VectorId> ids;
  for (std::size_t q = 0; q < results.size(); ++q) {
    ids.clear();
    for (const auto& r : results[q]) ids.push_back(r.id);
    sum += recall_at_k(ids, truth.row(q), k);
  }
  return sum / static_cast<double>(results.size());
}

}  // namespace vsearch
