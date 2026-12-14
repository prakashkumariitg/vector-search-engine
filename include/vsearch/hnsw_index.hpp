#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "vsearch/graph_search.hpp"
#include "vsearch/layered_graph.hpp"
#include "vsearch/level_generator.hpp"
#include "vsearch/types.hpp"

namespace vsearch {

struct HnswParams {
  std::size_t m = 16;                 // links a new node makes on each of its layers
  std::size_t max_degree = 0;         // cap on upper layers; 0 means m
  std::size_t max_degree0 = 0;        // cap on layer 0; 0 means 2 * m
  std::size_t ef_construction = 200;  // beam width while inserting
  std::uint64_t seed = 42;            // for the random levels: same seed, same graph
};

// Hierarchical navigable small world index (Malkov & Yashunin, arXiv 1603.09320).
// Insert (Algorithm 1): from the entry point, greedy search (ef = 1) down through the layers above the new
// node's level, then on each of its layers search with ef = efConstruction, link to the m closest both ways,
// trim over-full lists to that layer's cap, and use all results as entry points for the layer below.
class HnswIndex {
 public:
  // Throws std::invalid_argument if dim is 0, m < 2, a cap < m, or ef_construction is 0.
  HnswIndex(std::size_t dim, Metric metric, HnswParams params = {});

  // Same input rules as the other indexes: right length, finite values, new id.
  void add(VectorId id, std::span<const float> vector);

  // As add, with the level chosen by the caller instead of at random. For tests and worked examples.
  void add_with_level(VectorId id, std::span<const float> vector, int level);

  std::size_t dim() const { return dim_; }
  std::size_t size() const { return ids_.size(); }
  bool contains(VectorId id) const { return node_of_.contains(id); }
  const HnswParams& params() const { return params_; }
  const LayeredGraph& graph() const { return graph_; }  // for tests and invariant checks
  VectorId id_of(NodeId node) const { return ids_[node]; }

 private:
  std::span<const float> vector_of(NodeId node) const { return {data_.data() + node * dim_, dim_}; }
  void insert(VectorId id, std::span<const float> vector, int level);
  void shrink(NodeId node, int layer);  // keep the layer's cap of links closest to node

  std::size_t dim_;
  Metric metric_;
  HnswParams params_;
  LevelGenerator levels_;
  LayeredGraph graph_;
  std::vector<float> data_;                       // row-major, one row per node
  std::vector<VectorId> ids_;                     // node -> user id
  std::unordered_map<VectorId, NodeId> node_of_;
};

}  // namespace vsearch
