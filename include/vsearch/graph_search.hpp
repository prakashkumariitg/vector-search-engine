#pragma once

// Beam search over one layer of a proximity graph: Algorithm 2 (SEARCH-LAYER) of the HNSW paper
// (Malkov & Yashunin, arXiv 1603.09320). Generic over how neighbours are stored and how distance is computed,
// so flat NSW and every HNSW layer use the same code.

#include <cstddef>
#include <cstdint>
#include <queue>
#include <span>
#include <stdexcept>
#include <vector>

#include "vsearch/types.hpp"
#include "vsearch/visited_table.hpp"

namespace vsearch {

using NodeId = std::uint32_t;

// Returns up to ef nodes, closest first (ties by id), found by best-first search from the entry points.
//   neighbours(NodeId)  -> a range of NodeId: the node's links on this layer
//   distance(NodeId)    -> float: the node's distance to the query (smaller = closer)
// Each node's distance is computed at most once. With ef >= the number of nodes reachable from the entry
// points, every reachable node is examined, so the result is exact. Throws std::invalid_argument if ef is 0.
// `visited` is scratch space, reused across calls to avoid allocating (start() is called here).
template <typename NeighboursFn, typename DistanceFn>
std::vector<SearchResult> search_layer(std::span<const NodeId> entry_points, std::size_t ef, NeighboursFn&& neighbours,
                                       DistanceFn&& distance, VisitedTable& visited) {
  if (ef == 0) throw std::invalid_argument("ef must be at least 1");

  auto worse = [](const SearchResult& a, const SearchResult& b) { return closer(b, a); };
  // candidates: min-heap, closest on top = what to expand next.
  std::priority_queue<SearchResult, std::vector<SearchResult>, decltype(worse)> candidates(worse);
  // results: max-heap of the ef best so far, worst on top = the bar a new node has to beat.
  std::priority_queue<SearchResult, std::vector<SearchResult>, decltype(&closer)> results(&closer);
  visited.start();

  auto offer = [&](NodeId node) {
    const SearchResult hit{node, distance(node)};
    if (results.size() < ef || closer(hit, results.top())) {
      candidates.push(hit);
      results.push(hit);
      if (results.size() > ef) results.pop();  // evict the worst
    }
  };

  for (const NodeId ep : entry_points) {
    if (visited.first_visit(ep)) offer(ep);
  }

  while (!candidates.empty()) {
    const SearchResult c = candidates.top();
    // c is the closest unexpanded node. If even c is worse than the worst result, no candidate can improve
    // the results (assuming good nodes are reached through good nodes): stop.
    if (closer(results.top(), c)) break;
    candidates.pop();
    for (const NodeId e : neighbours(static_cast<NodeId>(c.id))) {
      if (visited.first_visit(e)) offer(e);
    }
  }

  std::vector<SearchResult> out(results.size());
  for (auto it = out.rbegin(); it != out.rend(); ++it) {  // the max-heap pops worst first
    *it = results.top();
    results.pop();
  }
  return out;
}

// As above with a fresh table: simpler, allocates per call. For tests and one-off searches.
template <typename NeighboursFn, typename DistanceFn>
std::vector<SearchResult> search_layer(std::span<const NodeId> entry_points, std::size_t ef, NeighboursFn&& neighbours,
                                       DistanceFn&& distance) {
  VisitedTable visited;
  return search_layer(entry_points, ef, neighbours, distance, visited);
}

}  // namespace vsearch
