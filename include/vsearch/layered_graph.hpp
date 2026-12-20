#pragma once

// The multi-layer link structure of an HNSW index. Node n exists on layers 0..level(n) and has one link list
// per layer. Layer 0 allows max_degree0 links (2M in the paper), upper layers max_degree (M).
// The entry point is a node on the highest layer; a taller new node takes over.
//
// Layout (ADR 0015): flat arrays with a fixed-size slot per list, as hnswlib does, instead of a std::vector per
// list. A slot is [count, link 0, ..., link cap] (cap + 1 link places: a list briefly holds one extra before a
// trim).
//   - level0_: one slot per node, node n at n * stride0_. Reading a list is one address calculation: no pointer
//     chase, no per-list heap block.
//   - upper_: the slots of nodes with level >= 1 (about 1/M of them), one per layer 1..level, consecutive;
//     upper_offset_[n] says where node n's first one starts.
//
// links() returns a view into these arrays. **Never keep one across add_node**: adding a node may grow (move) the
// arrays and leave old views dangling. Our insert adds the node before linking, so it never does.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "vsearch/graph_search.hpp"  // NodeId

namespace vsearch {

class LayeredGraph {
 public:
  static constexpr NodeId kNoNode = std::numeric_limits<NodeId>::max();

  LayeredGraph(std::size_t max_degree, std::size_t max_degree0)
      : max_degree_(max_degree), max_degree0_(max_degree0), stride0_(max_degree0 + 2), stride_(max_degree + 2) {
    if (max_degree == 0 || max_degree0 == 0) throw std::invalid_argument("degree caps must be at least 1");
  }

  // Adds a node that exists on layers 0..level, with empty link lists. Returns its number (0, 1, 2, ...).
  NodeId add_node(int level) {
    if (level < 0) throw std::invalid_argument("level must be >= 0");
    if (levels_.size() >= kNoNode) throw std::length_error("too many nodes");
    const auto node = static_cast<NodeId>(levels_.size());
    const std::size_t upper_slots = static_cast<std::size_t>(level) * stride_;
    if (upper_.size() + upper_slots > std::numeric_limits<std::uint32_t>::max()) {
      throw std::length_error("too many upper-layer links");
    }
    level0_.resize(level0_.size() + stride0_, 0);  // count 0, slots zeroed
    upper_offset_.push_back(static_cast<std::uint32_t>(upper_.size()));
    upper_.resize(upper_.size() + upper_slots, 0);
    levels_.push_back(level);
    if (layer_sizes_.size() < static_cast<std::size_t>(level) + 1) {
      layer_sizes_.resize(static_cast<std::size_t>(level) + 1, 0);
    }
    for (int l = 0; l <= level; ++l) ++layer_sizes_[static_cast<std::size_t>(l)];
    if (entry_point_ == kNoNode || level > max_level_) {  // first node, or taller than everyone: new entry point
      entry_point_ = node;
      max_level_ = level;
    }
    return node;
  }

  // Room for `nodes` nodes without growing level0_ (upper layers are random, so they still grow by doubling).
  void reserve(std::size_t nodes) {
    level0_.reserve(nodes * stride0_);
    levels_.reserve(nodes);
    upper_offset_.reserve(nodes);
  }
  std::size_t size() const { return levels_.size(); }
  int level(NodeId node) const { return levels_.at(node); }
  NodeId entry_point() const { return entry_point_; }  // kNoNode while empty
  int max_level() const { return max_level_; }         // -1 while empty
  std::size_t layer_size(int layer) const {            // nodes that exist on this layer
    return layer >= 0 && static_cast<std::size_t>(layer) < layer_sizes_.size()
               ? layer_sizes_[static_cast<std::size_t>(layer)]
               : 0;
  }
  std::size_t degree_cap(int layer) const { return layer == 0 ? max_degree0_ : max_degree_; }
  // Most links a list can hold at once: the cap, plus one held briefly before a trim.
  std::size_t slot_capacity(int layer) const { return degree_cap(layer) + 1; }

  // The node's links on a layer. Throws std::out_of_range if the node doesn't exist on that layer.
  // A view into the graph's arrays: valid until the next add_node.
  std::span<const NodeId> links(NodeId node, int layer) const {
    const NodeId* s = slot(node, layer);
    return {s + 1, s[0]};
  }

  // Appends one link. Throws std::length_error if the list already holds slot_capacity links.
  void add_link(NodeId node, int layer, NodeId other) {
    NodeId* s = slot(node, layer);
    if (s[0] >= slot_capacity(layer)) throw std::length_error(full_message(node, layer));
    s[1 + s[0]] = other;
    ++s[0];
  }
  // Replaces the node's list on a layer. Throws std::length_error if more than slot_capacity links.
  void set_links(NodeId node, int layer, std::span<const NodeId> links) {
    NodeId* s = slot(node, layer);
    if (links.size() > slot_capacity(layer)) throw std::length_error(full_message(node, layer));
    std::copy(links.begin(), links.end(), s + 1);
    s[0] = static_cast<NodeId>(links.size());
  }
  void set_links(NodeId node, int layer, std::initializer_list<NodeId> links) {
    set_links(node, layer, std::span<const NodeId>(links.begin(), links.size()));
  }

  // Names the entry point and top layer. For HnswIndex::add_many, which adds all its nodes first and links them
  // afterwards, so the entry point must move only when a node is linked. The caller keeps it consistent.
  void set_entry_point(NodeId node, int max_level) {
    entry_point_ = node;
    max_level_ = max_level;
  }

  // Tests only: states a corrupt file could produce (Day 16), so the invariant checker's rules 6 and 7 can be
  // tested now. Normal code never calls these.
  void set_entry_point_for_testing(NodeId node, int max_level) {
    entry_point_ = node;
    max_level_ = max_level;
  }
  void set_layer_size_for_testing(int layer, std::size_t size) {
    layer_sizes_.at(static_cast<std::size_t>(layer)) = size;
  }

  // Memory, counted from the containers (capacity, not size), for the bench and ADRs 0010 / 0015.
  struct Memory {
    std::size_t link_bytes = 0;    // the slot arrays (counts + link places, used or not)
    std::size_t header_bytes = 0;  // per-node bookkeeping: level and upper-layer offset
    std::size_t allocations = 0;   // separate heap blocks
    std::size_t links = 0;         // total links stored
    std::size_t total() const { return link_bytes + header_bytes; }
  };
  Memory memory() const {
    Memory m;
    m.link_bytes = (level0_.capacity() + upper_.capacity()) * sizeof(NodeId);
    m.header_bytes = levels_.capacity() * sizeof(int) + upper_offset_.capacity() * sizeof(std::uint32_t);
    for (const std::size_t c : {level0_.capacity(), upper_.capacity(), levels_.capacity(), upper_offset_.capacity()}) {
      m.allocations += c > 0 ? 1 : 0;
    }
    for (NodeId n = 0; n < size(); ++n) {
      for (int l = 0; l <= levels_[n]; ++l) m.links += links(n, l).size();
    }
    return m;
  }

 private:
  // Start of the node's slot on a layer: [count, links...]. One body for const and non-const callers.
  template <typename Self>
  static auto* slot_of(Self& self, NodeId node, int layer) {
    const int level = self.levels_.at(node);
    if (layer < 0 || layer > level) {
      throw std::out_of_range("node " + std::to_string(node) + " has level " + std::to_string(level) +
                              ", not on layer " + std::to_string(layer));
    }
    if (layer == 0) return self.level0_.data() + static_cast<std::size_t>(node) * self.stride0_;
    return self.upper_.data() + self.upper_offset_[node] + static_cast<std::size_t>(layer - 1) * self.stride_;
  }
  const NodeId* slot(NodeId node, int layer) const { return slot_of(*this, node, layer); }
  NodeId* slot(NodeId node, int layer) { return slot_of(*this, node, layer); }
  std::string full_message(NodeId node, int layer) const {
    return "node " + std::to_string(node) + " layer " + std::to_string(layer) + ": list full (" +
           std::to_string(slot_capacity(layer)) + " links)";
  }

  std::size_t max_degree_;
  std::size_t max_degree0_;
  std::size_t stride0_;  // values per layer-0 slot: count + (max_degree0 + 1) links
  std::size_t stride_;   // values per upper-layer slot: count + (max_degree + 1) links
  std::vector<NodeId> level0_;
  std::vector<NodeId> upper_;
  std::vector<std::uint32_t> upper_offset_;
  std::vector<int> levels_;
  std::vector<std::size_t> layer_sizes_;
  NodeId entry_point_ = kNoNode;
  int max_level_ = -1;
};

}  // namespace vsearch
