#include "vsearch/hnsw_index.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

#include "check_vector.hpp"
#include "vsearch/distance.hpp"
#include "vsearch/neighbour_selection.hpp"
#include "vsearch/prefetch.hpp"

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

void HnswIndex::require_floats(const char* what) const {
  if (floats_dropped_) {
    throw std::logic_error(std::string(what) + " needs the float32 vectors, which drop_float_vectors() freed");
  }
}

bool HnswIndex::remove(VectorId id) {
  const auto it = node_of_.find(id);
  if (it == node_of_.end()) return false;
  deleted_[it->second] = 1;
  node_of_.erase(it);
  ++deleted_count_;
  return true;
}

void HnswIndex::require_no_deletions() const {
  if (deleted_count_ > 0) {
    throw std::logic_error("save: " + std::to_string(deleted_count_) +
                           " vectors are deleted and file format v1 can't record that; rebuild without them first");
  }
}

void HnswIndex::set_rerank(std::size_t candidates) {
  if (candidates > 0) require_floats("re-ranking");
  rerank_ = candidates;
}

void HnswIndex::drop_float_vectors() {
  if (!quantizer_) throw std::logic_error("drop_float_vectors() needs quantize() first");
  std::vector<float>().swap(data_);  // frees the memory (clear() would keep the capacity)
  rerank_ = 0;
  floats_dropped_ = true;
}

void HnswIndex::add(VectorId id, std::span<const float> input) {
  require_floats("add");
  std::vector<float> buffer;
  const std::span<const float> vector = detail::prepare(input, dim_, metric_, "vector", buffer);
  if (node_of_.contains(id)) throw std::invalid_argument("id " + std::to_string(id) + " is already in the index");
  insert(id, vector, levels_.next());
}

void HnswIndex::add_with_level(VectorId id, std::span<const float> input, int level) {
  require_floats("add");
  std::vector<float> buffer;
  const std::span<const float> vector = detail::prepare(input, dim_, metric_, "vector", buffer);
  if (node_of_.contains(id)) throw std::invalid_argument("id " + std::to_string(id) + " is already in the index");
  if (level < 0) throw std::invalid_argument("level must be >= 0");
  insert(id, vector, level);
}

void HnswIndex::insert(VectorId id, std::span<const float> vector, int level) {
  if (node_count() >= LayeredGraph::kNoNode) throw std::length_error("too many vectors");

  // Read the entry point and top layer BEFORE adding the node: add_node makes a taller node the entry point,
  // and the new node must not start its search from itself.
  const NodeId entry = graph_.entry_point();
  const int top = graph_.max_level();

  const NodeId node = graph_.add_node(level);
  data_.insert(data_.end(), vector.begin(), vector.end());
  encode_last();
  ids_.push_back(id);
  deleted_.push_back(0);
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

// add_many's locks. A link list is read (copied) and written only under its stripe's lock; the entry point and
// top layer only under `entry`. No thread ever holds two stripe locks at once, so no lock cycle, no deadlock.
// Striped (node n -> lock n mod 65,536) instead of one mutex per node: fixed memory (a std::mutex is 40-80 bytes,
// as much as a node's links), and two nodes sharing a lock only wait a little more.
struct HnswIndex::BuildLocks {
  static constexpr std::size_t kStripes = std::size_t{1} << 16;
  std::mutex entry;
  std::unique_ptr<std::mutex[]> stripes = std::make_unique<std::mutex[]>(kStripes);
  std::mutex& of(NodeId node) { return stripes[node & (kStripes - 1)]; }
};

void HnswIndex::add_many(std::span<const VectorId> ids, std::span<const float> vectors, std::size_t threads) {
  require_floats("add");
  if (vectors.size() != ids.size() * dim_) throw std::invalid_argument("vectors must hold ids.size() * dim() floats");
  const std::size_t n = ids.size();
  if (node_count() + n >= LayeredGraph::kNoNode) throw std::length_error("too many vectors");
  auto row = [&](std::size_t i) { return vectors.subspan(i * dim_, dim_); };

  // Check everything first: a bad row or id leaves the index unchanged.
  std::vector<float> buffer;
  std::unordered_set<VectorId> batch;
  batch.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    (void)detail::prepare(row(i), dim_, metric_, "vector", buffer);
    if (node_of_.contains(ids[i]))
      throw std::invalid_argument("id " + std::to_string(ids[i]) + " is already in the index");
    if (!batch.insert(ids[i]).second) throw std::invalid_argument("id " + std::to_string(ids[i]) + " appears twice");
  }

  // Phase A, one thread: every node, vector and id, levels drawn in order (as add() would). Nothing grows after
  // this, so the threads never see an array move. add_node makes taller nodes the entry point at once; put the
  // old one back: a node becomes the entry point only once it is linked.
  reserve(node_count() + n);
  const NodeId first = static_cast<NodeId>(node_count());
  const NodeId old_entry = graph_.entry_point();
  const int old_top = graph_.max_level();
  for (std::size_t i = 0; i < n; ++i) {
    const std::span<const float> v = detail::prepare(row(i), dim_, metric_, "vector", buffer);
    const NodeId node = graph_.add_node(levels_.next());
    data_.insert(data_.end(), v.begin(), v.end());
    encode_last();
    ids_.push_back(ids[i]);
    deleted_.push_back(0);
    node_of_.emplace(ids[i], node);
  }
  graph_.set_entry_point(old_entry, old_top);

  // Phase B, `threads` threads: link the nodes, taking them in order from a shared counter.
  if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
  threads = std::min(threads, std::max<std::size_t>(n, 1));
  BuildLocks locks;
  std::atomic<std::size_t> next{0};
  std::exception_ptr error;  // can only be std::bad_alloc: the inputs were checked
  std::mutex error_mutex;
  auto work = [&] {
    try {
      for (std::size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
        link_concurrently(first + static_cast<NodeId>(i), locks);
      }
    } catch (...) {
      const std::lock_guard<std::mutex> lock(error_mutex);
      if (!error) error = std::current_exception();
      next.store(n);  // the others stop after their current node
    }
  };
  if (threads == 1) {
    work();
  } else {
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (std::size_t t = 0; t < threads; ++t) pool.emplace_back(work);
    for (std::thread& th : pool) th.join();
  }
  if (error) std::rethrow_exception(error);
}

void HnswIndex::link_concurrently(NodeId node, BuildLocks& locks) {
  const int level = graph_.level(node);
  // Read the entry point under its lock. A node taller than the current top keeps the lock for its whole insert
  // (about 5 in a million): it becomes the entry point at the end, and nobody starts from a half-linked one.
  std::unique_lock<std::mutex> entry_lock(locks.entry);
  const NodeId entry = graph_.entry_point();
  const int top = graph_.max_level();
  if (entry == LayeredGraph::kNoNode) {  // the very first node: nothing to link to
    graph_.set_entry_point(node, level);
    return;
  }
  if (level <= top) entry_lock.unlock();

  const std::span<const float> v = vector_of(node);
  auto distance = [&](NodeId n) { return metric_distance(metric_, v, vector_of(n)); };
  const VisitedPool::Lease lease = search_visited_.borrow();
  VisitedTable& visited = *lease;
  // Neighbour lists are copied under their lock; search_layer reads one list at a time, so one buffer will do.
  std::vector<NodeId> copy;
  auto locked_links = [&](int layer) {
    return [&, layer](NodeId n) -> std::span<const NodeId> {
      const std::lock_guard<std::mutex> lock(locks.of(n));
      const std::span<const NodeId> links = graph_.links(n, layer);
      copy.assign(links.begin(), links.end());
      return copy;
    };
  };
  // Appends `to` to from's list unless it's there already (two nodes linked at the same time can pick each
  // other), and trims the list if that overfilled it (other threads may have added links to it meanwhile).
  auto link = [&](NodeId from, NodeId to, int layer) {
    const std::lock_guard<std::mutex> lock(locks.of(from));
    const std::span<const NodeId> links = graph_.links(from, layer);
    if (std::find(links.begin(), links.end(), to) != links.end()) return;
    graph_.add_link(from, layer, to);
    if (graph_.links(from, layer).size() > graph_.degree_cap(layer)) shrink(from, layer);
  };

  // As insert(): greedy descent above the node's level, then a beam search and linking on each of its layers.
  NodeId from = entry;
  for (int layer = top; layer > level; --layer) {
    const NodeId start[] = {from};
    from = static_cast<NodeId>(search_layer(start, 1, locked_links(layer), distance, visited).front().id);
  }
  std::vector<NodeId> entry_points{from};
  for (int layer = std::min(top, level); layer >= 0; --layer) {
    auto found = search_layer(entry_points, std::max(params_.ef_construction, params_.m), locked_links(layer), distance,
                              visited);
    entry_points.clear();  // all results seed the next layer down
    for (const SearchResult& r : found) entry_points.push_back(static_cast<NodeId>(r.id));
    // Another thread may already have linked to this node, so its own search can find it: never link to itself.
    std::erase_if(found, [node](const SearchResult& r) { return r.id == node; });
    for (const SearchResult& chosen : select(found, params_.m)) {
      const auto neighbour = static_cast<NodeId>(chosen.id);
      link(node, neighbour, layer);  // one lock at a time
      link(neighbour, node, layer);
    }
  }
  if (level > top) graph_.set_entry_point(node, level);  // still holding the entry lock
}

GraphReport HnswIndex::check() const {
  GraphReport r = check_graph(graph_);
  const std::size_t n = graph_.size();  // rule 8: the index's tables agree with the graph
  if (ids_.size() != n) r.add(std::to_string(ids_.size()) + " ids for " + std::to_string(n) + " nodes");
  if (deleted_.size() != ids_.size()) {
    r.add(std::to_string(deleted_.size()) + " deletion marks for " + std::to_string(ids_.size()) + " nodes");
    return r;
  }
  const std::size_t marked = static_cast<std::size_t>(std::count(deleted_.begin(), deleted_.end(), 1));
  if (marked != deleted_count_) {
    r.add(std::to_string(marked) + " nodes marked deleted, the count says " + std::to_string(deleted_count_));
  }
  if (node_of_.size() != ids_.size() - marked) {
    r.add("id map has " + std::to_string(node_of_.size()) + " entries for " + std::to_string(ids_.size() - marked) +
          " live nodes");
  }
  for (NodeId node = 0; node < ids_.size(); ++node) {
    const auto it = node_of_.find(ids_[node]);
    if (deleted_[node] != 0) {  // a tombstone: its id is free, or belongs to a newer, live node
      if (it != node_of_.end() && (it->second == node || deleted_[it->second] != 0)) {
        r.add("deleted node " + std::to_string(node) + ": id " + std::to_string(ids_[node]) + " still maps to it");
      }
    } else if (it == node_of_.end() || it->second != node) {
      r.add("node " + std::to_string(node) + ": id " + std::to_string(ids_[node]) + " doesn't map back to it");
    }
  }
  const std::size_t floats = floats_dropped_ ? 0 : n * dim_;
  if (data_.size() != floats) {
    r.add(std::to_string(data_.size()) + " floats stored, expected " + std::to_string(floats));
  }
  if (quantizer_ && codes_.size() != n * dim_) {
    r.add(std::to_string(codes_.size()) + " code bytes stored, expected " + std::to_string(n * dim_));
  }
  return r;
}

void HnswIndex::quantize() {
  require_floats("quantize");
  if (metric_ == Metric::kInnerProduct) throw std::invalid_argument("quantized search supports l2 and cosine only");
  if (node_count() == 0) throw std::logic_error("quantize() needs vectors to train on");
  ScalarQuantizer q = ScalarQuantizer::train(data_, dim_);
  std::vector<std::uint8_t> codes(data_.size());
  std::size_t clamped = 0;
  for (std::size_t node = 0; node < node_count(); ++node) {
    clamped += q.encode(vector_of(static_cast<NodeId>(node)), {codes.data() + node * dim_, dim_});
  }
  quantizer_.emplace(std::move(q));  // nothing above changed the index, so a throw leaves it as it was
  codes_ = std::move(codes);
  codes_.reserve(data_.capacity());
  clamped_ = clamped;
}

void HnswIndex::encode_last() {
  if (!quantizer_) return;
  const std::size_t node = data_.size() / dim_ - 1;
  codes_.resize(data_.size());
  clamped_ += quantizer_->encode(vector_of(static_cast<NodeId>(node)), {codes_.data() + node * dim_, dim_});
}

void HnswIndex::reserve(std::size_t n) {
  deleted_.reserve(n);
  if (!floats_dropped_) data_.reserve(n * dim_);
  if (quantizer_) codes_.reserve(n * dim_);
  ids_.reserve(n);
  node_of_.reserve(n);
  graph_.reserve(n);
}

std::vector<SearchResult> HnswIndex::search(std::span<const float> input, std::size_t k, std::size_t ef,
                                            SearchStats* stats) const {
  std::vector<float> buffer;
  const std::span<const float> query = detail::prepare(input, dim_, metric_, "query", buffer);
  if (k == 0 || size() == 0) return {};  // nothing live to return

  // Scratch for the visited marks, borrowed for this search only, so concurrent searches never share one
  // (ADR 0010, 0024).
  const VisitedPool::Lease lease = search_visited_.borrow();
  VisitedTable& visited = *lease;
  if (quantizer_) return search_quantized(query, k, ef, visited, stats);

  std::size_t computed = 0;
  auto distance = [&](NodeId n) {
    ++computed;
    return metric_distance(metric_, query, vector_of(n));
  };
  // Zoom in through the upper layers greedily, then one wide beam on layer 0.
  const NodeId start[] = {greedy_descent(graph_.entry_point(), graph_.max_level(), 0, distance, visited)};
  const std::size_t lines = std::min(prefetch_lines_, (dim_ * sizeof(float) + 63) / 64);  // never past the vector
  auto prefetch = [&](NodeId n) {
    const char* p = reinterpret_cast<const char*>(data_.data() + static_cast<std::size_t>(n) * dim_);
    for (std::size_t line = 0; line < lines; ++line) prefetch_read(p + line * 64);
  };
  auto results = layer0(start, std::max(ef, k), distance, visited, lines == 0, prefetch);

  if (results.size() > k) results.resize(k);
  for (SearchResult& r : results) r.id = ids_[r.id];  // node number -> user id
  if (stats != nullptr) stats->distance_computations = computed;
  return results;
}

// Search on the int8 codes (ADR 0031): the same walk as search() with the code distance and the codes prefetched;
// then the best rerank_ of the beam re-measured with float32 and re-sorted, or (rerank_ 0) the code distances kept.
std::vector<SearchResult> HnswIndex::search_quantized(std::span<const float> query, std::size_t k, std::size_t ef,
                                                      VisitedTable& visited, SearchStats* stats) const {
  const ScalarQuantizer& q = *quantizer_;
  std::size_t computed = 0;
  auto distance = [&](NodeId n) {
    ++computed;
    return q.l2_squared(query, code_of(n));
  };
  const NodeId start[] = {greedy_descent(graph_.entry_point(), graph_.max_level(), 0, distance, visited)};
  const std::size_t lines = std::min(prefetch_lines_, (dim_ + 63) / 64);  // a code is dim bytes
  auto prefetch = [&](NodeId n) {
    const auto* p = reinterpret_cast<const char*>(codes_.data() + static_cast<std::size_t>(n) * dim_);
    for (std::size_t line = 0; line < lines; ++line) prefetch_read(p + line * 64);
  };
  auto results = layer0(start, std::max(ef, k), distance, visited, lines == 0, prefetch);

  if (rerank_ > 0) {
    if (results.size() > rerank_) results.resize(std::max(rerank_, k));
    for (SearchResult& r : results) {
      r.distance = metric_distance(metric_, query, vector_of(static_cast<NodeId>(r.id)));
      ++computed;
    }
    std::sort(results.begin(), results.end(), closer);
  } else if (metric_ == Metric::kCosine) {
    for (SearchResult& r : results) r.distance *= 0.5f;  // unit vectors: |a - b|^2 = 2 - 2 cos, so 1 - cos = half
  }
  if (results.size() > k) results.resize(k);
  for (SearchResult& r : results) r.id = ids_[r.id];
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
