#pragma once

#include <cstddef>
#include <span>
#include <unordered_map>
#include <vector>

#include "vsearch/graph_search.hpp"
#include "vsearch/types.hpp"

namespace vsearch {

struct NswParams {
  std::size_t m = 16;                 // links a new node makes
  std::size_t max_degree = 0;         // most links a node keeps; 0 means 2 * m
  std::size_t ef_construction = 200;  // beam width of the search made during insertion
};

// A flat navigable small-world graph: one layer, built by inserting vectors one at a time.
// Insert: search the graph for the new vector's closest nodes, link it both ways to the m closest, and shrink
// any neighbour list that grows past max_degree to its closest links. Search: beam search from the entry point
// (the first vector inserted).
class NswIndex {
 public:
  // Throws std::invalid_argument if dim or m is 0, max_degree < m, or ef_construction is 0.
  NswIndex(std::size_t dim, Metric metric, NswParams params = {});

  // Same input rules as BruteForceIndex::add: right length, finite values, new id.
  void add(VectorId id, std::span<const float> vector);

  // The (approximately) k closest, closest first; equal distances in insertion order. Beam width max(ef, k).
  std::vector<SearchResult> search(std::span<const float> query, std::size_t k, std::size_t ef) const;

  std::size_t dim() const { return dim_; }
  std::size_t size() const { return ids_.size(); }
  bool contains(VectorId id) const { return node_of_.contains(id); }
  const NswParams& params() const { return params_; }

  // For tests and invariant checks. Nodes are numbered 0, 1, 2, ... in insertion order.
  const std::vector<NodeId>& links(NodeId node) const { return links_[node]; }
  VectorId id_of(NodeId node) const { return ids_[node]; }
  static constexpr NodeId kEntryPoint = 0;

 private:
  std::span<const float> vector_of(NodeId node) const { return {data_.data() + node * dim_, dim_}; }
  void shrink(NodeId node);  // keep the max_degree links closest to node

  std::size_t dim_;
  Metric metric_;
  NswParams params_;
  std::vector<float> data_;    // row-major, one row per node
  std::vector<VectorId> ids_;  // node -> user id
  std::unordered_map<VectorId, NodeId> node_of_;
  std::vector<std::vector<NodeId>> links_;  // node -> its links (directed: a shrink can drop one side)
  VisitedTable visited_;                    // scratch for insertion searches
  mutable VisitedPool search_visited_;      // scratch for searches, one per concurrent search (ADR 0024)
};

}  // namespace vsearch
