#pragma once

// How a node chooses which links to keep, from candidates measured from that node.
//   select_closest   paper Algorithm 3: the m closest.
//   select_heuristic paper Algorithm 4: closest first, keep a candidate only if no already-kept neighbour is
//                    closer to it than the node is. Keeps links pointing in different directions, so links
//                    between clusters survive (paper Fig. 2). ADR 0011.

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

#include "vsearch/types.hpp"

namespace vsearch {

// The m closest of the candidates (distances measured from the node choosing), closest first, ties by id.
inline std::vector<SearchResult> select_closest(std::span<const SearchResult> candidates, std::size_t m) {
  std::vector<SearchResult> sorted(candidates.begin(), candidates.end());
  const std::size_t keep = std::min(m, sorted.size());
  std::partial_sort(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(keep), sorted.end(), closer);
  sorted.resize(keep);
  return sorted;
}

// Algorithm 4. `between(a, b)` gives the distance between two candidates (same metric as the candidates'
// distances). Candidate e is skipped if some kept r has between(e, r) < e.distance: r "covers" e (ties keep e, as
// in hnswlib). Returns at most m, closest first; may return fewer. With keep_pruned, fills up to m with the
// closest skipped candidates (the paper's keepPrunedConnections). Costs up to |candidates| * m calls to between.
template <typename BetweenFn>
std::vector<SearchResult> select_heuristic(std::span<const SearchResult> candidates, std::size_t m,
                                           BetweenFn&& between, bool keep_pruned = false) {
  std::vector<SearchResult> sorted(candidates.begin(), candidates.end());
  std::sort(sorted.begin(), sorted.end(), closer);
  std::vector<SearchResult> kept, pruned;
  kept.reserve(m);
  for (const SearchResult& e : sorted) {
    if (kept.size() >= m) break;
    bool covered = false;
    for (const SearchResult& r : kept) {
      if (between(e.id, r.id) < e.distance) {
        covered = true;
        break;
      }
    }
    if (covered) {
      if (keep_pruned) pruned.push_back(e);
    } else {
      kept.push_back(e);
    }
  }
  for (std::size_t i = 0; keep_pruned && kept.size() < m && i < pruned.size(); ++i) kept.push_back(pruned[i]);
  std::sort(kept.begin(), kept.end(), closer);
  return kept;
}

}  // namespace vsearch
