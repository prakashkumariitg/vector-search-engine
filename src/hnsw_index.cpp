#include "vsearch/hnsw_index.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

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
    const auto found = search_layer(entry_points, std::max(params_.ef_construction, params_.m), layer_links(layer),
                                    distance, visited_);
    for (const SearchResult& chosen : select(found, params_.m)) {
      const auto neighbour = static_cast<NodeId>(chosen.id);
      graph_.add_link(node, layer, neighbour);
      graph_.add_link(neighbour, layer, node);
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
  // Scratch for the visited marks, borrowed for this search only, so concurrent searches never share one
  // (ADR 0010, 0024).
  const VisitedPool::Lease lease = search_visited_.borrow();
  VisitedTable& visited = *lease;
  // Zoom in through the upper layers greedily, then one wide beam on layer 0.
  const NodeId start[] = {greedy_descent(graph_.entry_point(), graph_.max_level(), 0, distance, visited)};
  auto results = search_layer(start, std::max(ef, k), layer_links(0), distance, visited);

  if (results.size() > k) results.resize(k);
  for (SearchResult& r : results) r.id = ids_[r.id];  // node number -> user id
  if (stats != nullptr) stats->distance_computations = computed;
  return results;
}

std::vector<std::vector<SearchResult>> HnswIndex::search_many(std::span<const float> queries, std::size_t k,
                                                              std::size_t ef, std::size_t threads,
                                                              SearchStats* stats) const {
  if (queries.size() % dim_ != 0) throw std::invalid_argument("queries must hold a whole number of vectors");
  const std::size_t n = queries.size() / dim_;
  if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
  threads = std::min(threads, std::max<std::size_t>(n, 1));

  std::vector<std::vector<SearchResult>> results(n);  // sized up front: each slot is written by one thread only
  std::atomic<std::size_t> next{0};                   // the next query nobody has taken yet
  std::atomic<bool> failed{false};
  std::exception_ptr error;  // the first exception; guarded by error_mutex
  std::mutex error_mutex;
  std::vector<std::size_t> computed(threads, 0);  // per thread, summed after join

  auto work = [&](std::size_t t) {
    SearchStats s;
    for (std::size_t i = next.fetch_add(1, std::memory_order_relaxed); i < n && !failed.load(std::memory_order_relaxed);
         i = next.fetch_add(1, std::memory_order_relaxed)) {
      try {
        results[i] = search(queries.subspan(i * dim_, dim_), k, ef, &s);
      } catch (...) {
        const std::lock_guard<std::mutex> lock(error_mutex);
        if (!error) error = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
        return;
      }
      computed[t] += s.distance_computations;
    }
  };
  if (threads == 1) {
    work(0);  // no thread to start
  } else {
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (std::size_t t = 0; t < threads; ++t) pool.emplace_back(work, t);
    for (std::thread& th : pool) th.join();  // join: everything the threads wrote is visible from here
  }
  if (error) std::rethrow_exception(error);
  if (stats != nullptr) {
    stats->distance_computations = 0;
    for (const std::size_t c : computed) stats->distance_computations += c;
  }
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
  std::vector<SearchResult> candidates;
  for (const NodeId other : graph_.links(node, layer)) {
    candidates.push_back({other, metric_distance(metric_, vector_of(node), vector_of(other))});
  }
  std::vector<NodeId> kept;
  for (const SearchResult& r : select(candidates, graph_.degree_cap(layer))) kept.push_back(static_cast<NodeId>(r.id));
  graph_.set_links(node, layer, kept);
}

}  // namespace vsearch
