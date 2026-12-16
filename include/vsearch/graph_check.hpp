#pragma once
// Structural invariants of a layered graph, checked by code instead of trusted (Day 12, ADR 0012).
// Run in every HNSW test after building, and (Day 16) after loading a file, where a corrupt file can produce any
// graph. Cost O(total links) plus one BFS per layer: not meant for every insert.
//
// Rules (violations):
//   1. each list within its layer's cap        5. a link on layer l points to a node with level >= l
//   2. no self-links                           6. the entry point exists and is on the top layer
//   3. no duplicate links in a list            7. layer sizes match a recount
//   4. links point to existing nodes
// Reported, not required: nodes unreachable from the entry point on each layer (trims can orphan nodes and
// simple selection made islands; nothing guarantees 0).
#include <cstddef>
#include <string>
#include <vector>

#include "vsearch/layered_graph.hpp"

namespace vsearch {

struct GraphReport {
  static constexpr std::size_t kMaxViolations = 20;  // a badly broken graph shouldn't print a million lines
  std::vector<std::string> violations;               // empty: every rule holds
  std::size_t violations_total = 0;                  // including those not stored past kMaxViolations
  std::vector<std::size_t> unreachable_per_layer;    // index = layer
  bool ok() const { return violations_total == 0; }
  void add(std::string message) {
    if (violations.size() < kMaxViolations) violations.push_back(std::move(message));
    ++violations_total;
  }
  std::string summary() const;  // all stored violations, one per line, plus the reachability counts
};

GraphReport check_graph(const LayeredGraph& graph);

}  // namespace vsearch
