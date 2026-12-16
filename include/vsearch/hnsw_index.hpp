#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "vsearch/graph_check.hpp"
#include "vsearch/graph_search.hpp"
#include "vsearch/layered_graph.hpp"
#include "vsearch/level_generator.hpp"
#include "vsearch/types.hpp"

namespace vsearch {

// Optional counters filled in by HnswIndex::search: work done, independent of machine speed.
struct SearchStats {
  std::size_t distance_computations = 0;
};

enum class Selection {
  kHeuristic,  // paper Algorithm 4: diverse links, keeps links between clusters (default, as in the paper/hnswlib)
  kSimple,     // paper Algorithm 3: the m closest (for comparison and worked examples)
};

struct HnswParams {
  std::size_t m = 16;                 // links a new node makes on each of its layers
  std::size_t max_degree = 0;         // cap on upper layers; 0 means m
  std::size_t max_degree0 = 0;        // cap on layer 0; 0 means 2 * m
  std::size_t ef_construction = 200;  // beam width while inserting
  std::uint64_t seed = 42;            // for the random levels: same seed, same graph
  Selection selection = Selection::kHeuristic;  // used for a new node's links and for trimming
  bool keep_pruned = false;           // heuristic only: fill up to the limit with skipped candidates
};

// Hierarchical navigable small world index (Malkov & Yashunin, arXiv 1603.09320).
// Insert (Algorithm 1): from the entry point, greedy search (ef = 1) down through the layers above the new
// node's level, then on each of its layers search with ef = efConstruction, link to the m closest both ways,
// trim over-full lists to that layer's cap, and use all results as entry points for the layer below.
class HnswIndex {
 public:
  // Throws std::invalid_argument if dim is 0, m < 2, a cap < m, or ef_construction is 0.
  HnswIndex(std::size_t dim, Metric metric, HnswParams params = {});

  // Room for `n` vectors in total, so adding up to n doesn't reallocate (growth by doubling left up to ~2x
  // the vector memory unused). Optional, like std::vector::reserve.
  void reserve(std::size_t n);

  // Same input rules as the other indexes: right length, finite values, new id.
  void add(VectorId id, std::span<const float> vector);

  // As add, with the level chosen by the caller instead of at random. For tests and worked examples.
  void add_with_level(VectorId id, std::span<const float> vector, int level);

  // Algorithm 5: greedy (ef = 1) from the entry point down to layer 1, then a beam search of width
  // max(ef, k) on layer 0. Returns the (approximately) k closest, closest first; equal distances in insertion
  // order; user ids. If stats is given, it receives the number of distance computations.
  std::vector<SearchResult> search(std::span<const float> query, std::size_t k, std::size_t ef,
                                   SearchStats* stats = nullptr) const;

  std::size_t dim() const { return dim_; }
  std::size_t size() const { return ids_.size(); }
  bool contains(VectorId id) const { return node_of_.contains(id); }
  const HnswParams& params() const { return params_; }
  const LayeredGraph& graph() const { return graph_; }  // for tests and invariant checks
  VectorId id_of(NodeId node) const { return ids_[node]; }

  // Graph invariants (check_graph) plus the index's own: one id per node, the id map agrees, vector storage holds
  // exactly size() * dim floats. Empty violations = all hold. For tests and after loading (ADR 0012).
  GraphReport check() const;

  // Bytes held, by part. The id map is an estimate (one hash node per id plus the bucket array).
  struct Memory {
    std::size_t vector_bytes = 0;
    std::size_t id_bytes = 0;
    LayeredGraph::Memory graph;
    std::size_t total() const { return vector_bytes + id_bytes + graph.total(); }
  };
  Memory memory() const {
    Memory m;
    m.vector_bytes = data_.capacity() * sizeof(float);
    m.id_bytes = ids_.capacity() * sizeof(VectorId) + node_of_.bucket_count() * sizeof(void*) +
                 node_of_.size() * (sizeof(void*) + sizeof(std::pair<const VectorId, NodeId>));
    m.graph = graph_.memory();
    return m;
  }

 private:
  std::span<const float> vector_of(NodeId node) const { return {data_.data() + node * dim_, dim_}; }
  void insert(VectorId id, std::span<const float> vector, int level);
  // A function giving a node's links on one layer, for search_layer.
  auto layer_links(int layer) const {
    return [this, layer](NodeId n) -> const std::vector<NodeId>& { return graph_.links(n, layer); };
  }
  // Greedy walk (ef = 1) from `from`, on each layer from `top` down to `stop` + 1. Returns where it ends:
  // the starting point for layer `stop`. Used by both insert (phase 1) and search.
  template <typename DistanceFn>
  NodeId greedy_descent(NodeId from, int top, int stop, DistanceFn&& distance, VisitedTable& visited) const {
    for (int layer = top; layer > stop; --layer) {
      const NodeId start[] = {from};
      from = static_cast<NodeId>(search_layer(start, 1, layer_links(layer), distance, visited).front().id);
    }
    return from;
  }
  void shrink(NodeId node, int layer);  // cut node's list on the layer back to its cap, with the selection rule
  // Chooses up to `limit` of `candidates` (distances measured from `node`) by params_.selection.
  std::vector<SearchResult> select(std::span<const SearchResult> candidates, std::size_t limit) const;

  std::size_t dim_;
  Metric metric_;
  HnswParams params_;
  LevelGenerator levels_;
  LayeredGraph graph_;
  std::vector<float> data_;                       // row-major, one row per node
  std::vector<VectorId> ids_;                     // node -> user id
  std::unordered_map<VectorId, NodeId> node_of_;
  VisitedTable visited_;                          // scratch for insertion searches
};

}  // namespace vsearch
