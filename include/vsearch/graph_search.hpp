#pragma once

// Beam search over one layer of a proximity graph: Algorithm 2 (SEARCH-LAYER) of the HNSW paper
// (Malkov & Yashunin, arXiv 1603.09320). Generic over how neighbours are stored and how distance is computed,
// so flat NSW and every HNSW layer use the same code.

#include <array>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "vsearch/types.hpp"
#include "vsearch/visited_table.hpp"

namespace vsearch {

using NodeId = std::uint32_t;

// Does nothing: the default for search_layer's prefetch.
struct NoPrefetch {
  void operator()(NodeId /*node*/) const {}
};

// Accepts every node: the default for search_layer's accept (no deletions).
struct AcceptAll {
  bool operator()(NodeId /*node*/) const { return true; }
};

// Returns up to ef nodes, closest first (ties by id), found by best-first search from the entry points.
//   neighbours(NodeId)  -> a range of NodeId: the node's links on this layer
//   distance(NodeId)    -> float: the node's distance to the query (smaller = closer)
//   prefetch(NodeId)    -> optional: a hint that distance(node) is coming (start loading its data). Called for each
//                          new neighbour of an expanded node before any of their distances (ADR 0028). Never
//                          changes the result: the same nodes are visited and offered in the same order.
// Each node's distance is computed at most once. With ef >= the number of nodes reachable from the entry
// points, every reachable node is examined, so the result is exact. Throws std::invalid_argument if ef is 0.
// `visited` is scratch space, reused across calls to avoid allocating (start() is called here).
// accept (ADR 0033): with a filter, every node is still walked through (deleted nodes are roads), but only accepted
// nodes enter the results, and the search stops early only once the results are full (else ef live results could be
// cut short behind deleted nodes). With AcceptAll the loop compiles to exactly the unfiltered search.
template <typename NeighboursFn, typename DistanceFn, typename PrefetchFn = NoPrefetch, typename AcceptFn = AcceptAll>
std::vector<SearchResult> search_layer(std::span<const NodeId> entry_points, std::size_t ef, NeighboursFn&& neighbours,
                                       DistanceFn&& distance, VisitedTable& visited, PrefetchFn&& prefetch = {},
                                       AcceptFn&& accept = {}) {
  constexpr bool kFiltered = !std::is_same_v<std::decay_t<AcceptFn>, AcceptAll>;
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
      if constexpr (kFiltered) {
        if (!accept(node)) return;  // walked through, never a result
      }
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
    if constexpr (kFiltered) {
      if (results.size() >= ef && closer(results.top(), c)) break;
    } else {
      if (closer(results.top(), c)) break;
    }
    candidates.pop();
    if constexpr (std::is_same_v<std::decay_t<PrefetchFn>, NoPrefetch>) {
      // No prefetching (building, NSW, prefetch_lines 0): the original one-pass loop. The two passes below cost
      // 4-10% when nothing is prefetched (ADR 0028).
      for (const NodeId e : neighbours(static_cast<NodeId>(c.id))) {
        if (visited.first_visit(e)) offer(e);
      }
    } else {
      // The new neighbours, collected before any of their distances, so all their data can be requested at once
      // (prefetch) and the loads overlap instead of each distance waiting for its own vector. A fixed buffer, not a
      // vector: no allocation (search_layer runs once per layer per query). A longer list is handled in batches, in
      // order (an HNSW layer-0 list holds at most 2M = 32 by default).
      constexpr std::size_t kBatch = 64;
      std::array<NodeId, kBatch> fresh;
      std::size_t count = 0;
      for (const NodeId e : neighbours(static_cast<NodeId>(c.id))) {  // pass 1: no vectors touched
        if (visited.first_visit(e)) {
          fresh[count++] = e;
          prefetch(e);
          if (count == kBatch) {  // full: measure this batch now (rare)
            for (std::size_t i = 0; i < count; ++i) offer(fresh[i]);
            count = 0;
          }
        }
      }
      for (std::size_t i = 0; i < count; ++i) offer(fresh[i]);  // pass 2: the distances, in the same order as before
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
