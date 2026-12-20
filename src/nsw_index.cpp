#include "vsearch/nsw_index.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "check_vector.hpp"
#include "vsearch/distance.hpp"
#include "vsearch/neighbour_selection.hpp"

namespace vsearch {

NswIndex::NswIndex(std::size_t dim, Metric metric, NswParams params) : dim_(dim), metric_(metric), params_(params) {
  if (params_.max_degree == 0) params_.max_degree = 2 * params_.m;
  if (dim == 0) throw std::invalid_argument("dimension must be at least 1");
  if (params_.m == 0) throw std::invalid_argument("m must be at least 1");
  if (params_.max_degree < params_.m) throw std::invalid_argument("max_degree must be at least m");
  if (params_.ef_construction == 0) throw std::invalid_argument("ef_construction must be at least 1");
}

void NswIndex::add(VectorId id, std::span<const float> input) {
  std::vector<float> buffer;
  const std::span<const float> vector = detail::prepare(input, dim_, metric_, "vector", buffer);
  if (node_of_.contains(id)) {
    throw std::invalid_argument("id " + std::to_string(id) + " is already in the index");
  }
  if (size() >= std::numeric_limits<NodeId>::max()) throw std::length_error("too many vectors");

  const auto node = static_cast<NodeId>(size());
  data_.insert(data_.end(), vector.begin(), vector.end());
  ids_.push_back(id);
  node_of_.emplace(id, node);
  links_.emplace_back();
  if (node == kEntryPoint) return;  // the first vector has nothing to link to

  // 1. Find the closest existing nodes. The new node has no links yet, so the search can't reach it.
  const std::span<const float> v = vector_of(node);
  const NodeId entry[] = {kEntryPoint};
  const auto found = search_layer(
      entry, std::max(params_.ef_construction, params_.m),
      [&](NodeId n) -> const std::vector<NodeId>& { return links_[n]; },
      [&](NodeId n) { return metric_distance(metric_, v, vector_of(n)); }, visited_);

  // 2-4. Link to the m closest, both ways; shrink neighbours that overflow.
  for (const SearchResult& chosen : select_closest(found, params_.m)) {
    const auto neighbour = static_cast<NodeId>(chosen.id);
    links_[node].push_back(neighbour);
    links_[neighbour].push_back(node);
    if (links_[neighbour].size() > params_.max_degree) shrink(neighbour);
  }
}

void NswIndex::shrink(NodeId node) {
  std::vector<SearchResult> candidates;
  candidates.reserve(links_[node].size());
  for (const NodeId other : links_[node]) {
    candidates.push_back({other, metric_distance(metric_, vector_of(node), vector_of(other))});
  }
  links_[node].clear();
  for (const SearchResult& kept : select_closest(candidates, params_.max_degree)) {
    links_[node].push_back(static_cast<NodeId>(kept.id));
  }
}

std::vector<SearchResult> NswIndex::search(std::span<const float> input, std::size_t k, std::size_t ef) const {
  std::vector<float> buffer;
  const std::span<const float> query = detail::prepare(input, dim_, metric_, "query", buffer);
  if (k == 0 || size() == 0) return {};

  // Scratch for the visited marks, borrowed for this search only (ADR 0010, 0024).
  const VisitedPool::Lease lease = search_visited_.borrow();
  VisitedTable& visited = *lease;
  const NodeId entry[] = {kEntryPoint};
  auto results = search_layer(
      entry, std::max(ef, k), [&](NodeId n) -> const std::vector<NodeId>& { return links_[n]; },
      [&](NodeId n) { return metric_distance(metric_, query, vector_of(n)); }, visited);
  if (results.size() > k) results.resize(k);
  for (SearchResult& r : results) r.id = ids_[r.id];  // node number -> user id
  return results;
}

}  // namespace vsearch
