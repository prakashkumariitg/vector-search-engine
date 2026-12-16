#include "vsearch/graph_check.hpp"

#include <algorithm>
#include <vector>

namespace vsearch {

namespace {

std::string at(NodeId node, int layer) {
  return "node " + std::to_string(node) + " layer " + std::to_string(layer) + ": ";
}

// Nodes on `layer` that a walk from `start` can't reach. Only follows links that pass rules 4 and 5, so a
// corrupt link can't make the walk read out of bounds.
std::size_t unreachable(const LayeredGraph& g, int layer, NodeId start) {
  std::vector<bool> seen(g.size(), false);
  std::vector<NodeId> todo{start};
  seen[start] = true;
  std::size_t reached = 1;
  while (!todo.empty()) {
    const NodeId cur = todo.back();
    todo.pop_back();
    for (const NodeId next : g.links(cur, layer)) {
      if (next < g.size() && g.level(next) >= layer && !seen[next]) {
        seen[next] = true;
        ++reached;
        todo.push_back(next);
      }
    }
  }
  return g.layer_size(layer) - reached;
}

}  // namespace

GraphReport check_graph(const LayeredGraph& g) {
  GraphReport r;
  const std::size_t n = g.size();
  if (n == 0) {
    if (g.entry_point() != LayeredGraph::kNoNode || g.max_level() != -1) r.add("empty graph has an entry point");
    return r;
  }

  std::vector<std::size_t> counted;  // rule 7: recount layer sizes
  // Rule 3 sorts a copy of each list so duplicates sit side by side. One buffer reused for every list: a hash set
  // per list was half the cost of loading a 200k index (one heap allocation per list, ~213,000 lists). ADR 0016.
  std::vector<NodeId> sorted;
  for (NodeId node = 0; node < n; ++node) {
    const int level = g.level(node);
    if (counted.size() < static_cast<std::size_t>(level) + 1) counted.resize(static_cast<std::size_t>(level) + 1, 0);
    for (int layer = 0; layer <= level; ++layer) {
      ++counted[static_cast<std::size_t>(layer)];
      const auto& links = g.links(node, layer);
      if (links.size() > g.degree_cap(layer)) {  // rule 1
        r.add(at(node, layer) + std::to_string(links.size()) + " links, cap " + std::to_string(g.degree_cap(layer)));
      }
      for (const NodeId other : links) {
        if (other == node) {  // rule 2
          r.add(at(node, layer) + "links to itself");
        } else if (other >= n) {  // rule 4
          r.add(at(node, layer) + "link to node " + std::to_string(other) + ", which doesn't exist");
        } else if (g.level(other) < layer) {  // rule 5
          r.add(at(node, layer) + "link to node " + std::to_string(other) + ", which has level " +
                std::to_string(g.level(other)));
        }
      }
      sorted.assign(links.begin(), links.end());  // rule 3
      std::sort(sorted.begin(), sorted.end());
      for (std::size_t i = 1; i < sorted.size(); ++i) {
        if (sorted[i] == sorted[i - 1]) r.add(at(node, layer) + "duplicate link to " + std::to_string(sorted[i]));
      }
    }
  }

  const NodeId ep = g.entry_point();  // rule 6
  const bool ep_ok = ep < n && g.level(ep) == g.max_level();
  if (ep >= n) {
    r.add("entry point " + std::to_string(ep) + " doesn't exist");
  } else if (!ep_ok) {
    r.add("entry point " + std::to_string(ep) + " has level " + std::to_string(g.level(ep)) + ", top layer is " +
          std::to_string(g.max_level()));
  }
  if (static_cast<int>(counted.size()) - 1 != g.max_level()) {
    r.add("max level " + std::to_string(g.max_level()) + ", tallest node has " + std::to_string(counted.size() - 1));
  }
  for (std::size_t l = 0; l < counted.size(); ++l) {  // rule 7
    if (g.layer_size(static_cast<int>(l)) != counted[l]) {
      r.add("layer " + std::to_string(l) + " size " + std::to_string(g.layer_size(static_cast<int>(l))) +
            ", recount " + std::to_string(counted[l]));
    }
  }

  if (ep_ok) {
    for (int layer = 0; layer <= g.max_level(); ++layer) r.unreachable_per_layer.push_back(unreachable(g, layer, ep));
  }
  return r;
}

std::string GraphReport::summary() const {
  std::string s;
  for (const auto& v : violations) s += v + "\n";
  if (violations_total > violations.size()) {
    s += "... and " + std::to_string(violations_total - violations.size()) + " more\n";
  }
  s += "unreachable per layer:";
  for (const std::size_t u : unreachable_per_layer) s += " " + std::to_string(u);
  return s;
}

}  // namespace vsearch
