#include "vsearch/hnsw_index.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "check_vector.hpp"
#include "vsearch/distance.hpp"
#include "vsearch/neighbour_selection.hpp"

namespace vsearch {

namespace {

// Fills in default caps and checks everything. Runs first in the constructor's initializer list, so every
// member is built from parameters already known to be valid.
HnswParams validated(std::size_t dim, HnswParams p) {
  if (p.max_degree == 0) p.max_degree = p.m;
  if (p.max_degree0 == 0) p.max_degree0 = 2 * p.m;
  if (dim == 0) throw std::invalid_argument("dimension must be at least 1");
  if (p.m < 2) throw std::invalid_argument("m must be at least 2");
  if (p.max_degree < p.m || p.max_degree0 < p.m) throw std::invalid_argument("degree caps must be at least m");
  if (p.ef_construction == 0) throw std::invalid_argument("ef_construction must be at least 1");
  return p;
}

}  // namespace

HnswIndex::HnswIndex(std::size_t dim, Metric metric, HnswParams params)
    : dim_(dim),
      metric_(metric),
      params_(validated(dim, params)),
      levels_(params_.m, params_.seed),
      graph_(params_.max_degree, params_.max_degree0) {}

void HnswIndex::add(VectorId id, std::span<const float> input) {
  std::vector<float> buffer;
  const std::span<const float> vector = detail::prepare(input, dim_, metric_, "vector", buffer);
  if (node_of_.contains(id)) throw std::invalid_argument("id " + std::to_string(id) + " is already in the index");
  insert(id, vector, levels_.next());
}

void HnswIndex::add_with_level(VectorId id, std::span<const float> input, int level) {
  std::vector<float> buffer;
  const std::span<const float> vector = detail::prepare(input, dim_, metric_, "vector", buffer);
  if (node_of_.contains(id)) throw std::invalid_argument("id " + std::to_string(id) + " is already in the index");
  if (level < 0) throw std::invalid_argument("level must be >= 0");
  insert(id, vector, level);
}

void HnswIndex::insert(VectorId id, std::span<const float> vector, int level) {
  if (size() >= LayeredGraph::kNoNode) throw std::length_error("too many vectors");

  // Read the entry point and top layer BEFORE adding the node: add_node makes a taller node the entry point,
  // and the new node must not start its search from itself.
  const NodeId entry = graph_.entry_point();
  const int top = graph_.max_level();

  const NodeId node = graph_.add_node(level);
  data_.insert(data_.end(), vector.begin(), vector.end());
  ids_.push_back(id);
  node_of_.emplace(id, node);
  if (entry == LayeredGraph::kNoNode) return;  // the first node: nothing to link to

  const std::span<const float> v = vector_of(node);
  auto distance = [&](NodeId n) { return metric_distance(metric_, v, vector_of(n)); };

  // Phase 1: zoom in. On layers above the new node's level it gets no links: a greedy walk (ef = 1) finds
  // a good starting point for the layer below.
  std::vector<NodeId> entry_points{greedy_descent(entry, top, level, distance, visited_)};

  // Phase 2: link in, on each layer the node lives on, from min(top, level) down to 0.
  for (int layer = std::min(top, level); layer >= 0; --layer) {
    const auto found =
        search_layer(entry_points, std::max(params_.ef_construction, params_.m), layer_links(layer), distance,
                     visited_);
    for (const SearchResult& chosen : select(found, params_.m)) {
      const auto neighbour = static_cast<NodeId>(chosen.id);
      graph_.links(node, layer).push_back(neighbour);
      graph_.links(neighbour, layer).push_back(node);
      if (graph_.links(neighbour, layer).size() > graph_.degree_cap(layer)) shrink(neighbour, layer);
    }
    entry_points.clear();  // all results seed the next layer down
    for (const SearchResult& r : found) entry_points.push_back(static_cast<NodeId>(r.id));
  }
  // If level > top, add_node already made this node the entry point.
}

GraphReport HnswIndex::check() const {
  GraphReport r = check_graph(graph_);
  const std::size_t n = graph_.size();  // rule 8: the index's tables agree with the graph
  if (ids_.size() != n) r.add(std::to_string(ids_.size()) + " ids for " + std::to_string(n) + " nodes");
  if (node_of_.size() != ids_.size()) {
    r.add("id map has " + std::to_string(node_of_.size()) + " entries for " + std::to_string(ids_.size()) + " ids");
  }
  for (NodeId node = 0; node < ids_.size(); ++node) {
    const auto it = node_of_.find(ids_[node]);
    if (it == node_of_.end() || it->second != node) {
      r.add("node " + std::to_string(node) + ": id " + std::to_string(ids_[node]) + " doesn't map back to it");
    }
  }
  if (data_.size() != n * dim_) {
    r.add(std::to_string(data_.size()) + " floats stored, expected " + std::to_string(n * dim_));
  }
  return r;
}

void HnswIndex::reserve(std::size_t n) {
  data_.reserve(n * dim_);
  ids_.reserve(n);
  node_of_.reserve(n);
  graph_.reserve(n);
}

std::vector<SearchResult> HnswIndex::search(std::span<const float> input, std::size_t k, std::size_t ef,
                                            SearchStats* stats) const {
  std::vector<float> buffer;
  const std::span<const float> query = detail::prepare(input, dim_, metric_, "query", buffer);
  if (k == 0 || size() == 0) return {};

  std::size_t computed = 0;
  auto distance = [&](NodeId n) {
    ++computed;
    return metric_distance(metric_, query, vector_of(n));
  };
  // Scratch for the visited marks: one per thread, so concurrent searches don't share it (ADR 0010).
  thread_local VisitedTable visited;
  // Zoom in through the upper layers greedily, then one wide beam on layer 0.
  const NodeId start[] = {greedy_descent(graph_.entry_point(), graph_.max_level(), 0, distance, visited)};
  auto results = search_layer(start, std::max(ef, k), layer_links(0), distance, visited);

  if (results.size() > k) results.resize(k);
  for (SearchResult& r : results) r.id = ids_[r.id];  // node number -> user id
  if (stats != nullptr) stats->distance_computations = computed;
  return results;
}

std::vector<SearchResult> HnswIndex::select(std::span<const SearchResult> candidates, std::size_t limit) const {
  if (params_.selection == Selection::kSimple) return select_closest(candidates, limit);
  auto between = [this](VectorId a, VectorId b) {
    return metric_distance(metric_, vector_of(static_cast<NodeId>(a)), vector_of(static_cast<NodeId>(b)));
  };
  return select_heuristic(candidates, limit, between, params_.keep_pruned);
}

void HnswIndex::shrink(NodeId node, int layer) {
  auto& links = graph_.links(node, layer);
  std::vector<SearchResult> candidates;
  candidates.reserve(links.size());
  for (const NodeId other : links) {
    candidates.push_back({other, metric_distance(metric_, vector_of(node), vector_of(other))});
  }
  links.clear();
  for (const SearchResult& kept : select(candidates, graph_.degree_cap(layer))) {
    links.push_back(static_cast<NodeId>(kept.id));
  }
}

}  // namespace vsearch
