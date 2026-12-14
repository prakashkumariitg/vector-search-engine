#pragma once

// The multi-layer link structure of an HNSW index. Node n exists on layers 0..level(n) and has one link list
// per layer. Layer 0 allows max_degree0 links (2M in the paper), upper layers max_degree (M).
// The entry point is a node on the highest layer; a taller new node takes over.

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "vsearch/graph_search.hpp"  // NodeId

namespace vsearch {

class LayeredGraph {
 public:
  static constexpr NodeId kNoNode = std::numeric_limits<NodeId>::max();

  LayeredGraph(std::size_t max_degree, std::size_t max_degree0)
      : max_degree_(max_degree), max_degree0_(max_degree0) {
    if (max_degree == 0 || max_degree0 == 0) throw std::invalid_argument("degree caps must be at least 1");
  }

  // Adds a node that exists on layers 0..level, with empty link lists. Returns its number (0, 1, 2, ...).
  NodeId add_node(int level) {
    if (level < 0) throw std::invalid_argument("level must be >= 0");
    if (links_.size() >= kNoNode) throw std::length_error("too many nodes");
    const auto node = static_cast<NodeId>(links_.size());
    links_.emplace_back(static_cast<std::size_t>(level) + 1);
    if (layer_sizes_.size() < links_.back().size()) layer_sizes_.resize(links_.back().size(), 0);
    for (int l = 0; l <= level; ++l) ++layer_sizes_[static_cast<std::size_t>(l)];
    if (entry_point_ == kNoNode || level > max_level_) {  // first node, or taller than everyone: new entry point
      entry_point_ = node;
      max_level_ = level;
    }
    return node;
  }

  std::size_t size() const { return links_.size(); }
  int level(NodeId node) const { return static_cast<int>(links_.at(node).size()) - 1; }
  NodeId entry_point() const { return entry_point_; }  // kNoNode while empty
  int max_level() const { return max_level_; }           // -1 while empty
  std::size_t layer_size(int layer) const {              // nodes that exist on this layer
    return layer >= 0 && static_cast<std::size_t>(layer) < layer_sizes_.size()
               ? layer_sizes_[static_cast<std::size_t>(layer)]
               : 0;
  }
  std::size_t degree_cap(int layer) const { return layer == 0 ? max_degree0_ : max_degree_; }

 private:
  // One body for both accessors: Self is LayeredGraph or const LayeredGraph, so constness carries through.
  template <typename Self>
  static auto& slot(Self& self, NodeId node, int layer) {
    auto& per_layer = self.links_.at(node);
    if (layer < 0 || static_cast<std::size_t>(layer) >= per_layer.size()) {
      throw std::out_of_range("node " + std::to_string(node) + " has level " +
                              std::to_string(per_layer.size() - 1) + ", not on layer " + std::to_string(layer));
    }
    return per_layer[static_cast<std::size_t>(layer)];
  }

 public:
  // The node's links on a layer. Throws std::out_of_range if the node doesn't exist on that layer.
  const std::vector<NodeId>& links(NodeId node, int layer) const { return slot(*this, node, layer); }
  std::vector<NodeId>& links(NodeId node, int layer) { return slot(*this, node, layer); }

 private:
  std::size_t max_degree_;
  std::size_t max_degree0_;
  std::vector<std::vector<std::vector<NodeId>>> links_;  // node -> layer -> links (layout tuned on Day 15)
  std::vector<std::size_t> layer_sizes_;
  NodeId entry_point_ = kNoNode;
  int max_level_ = -1;
};

}  // namespace vsearch
