#pragma once

// How a node chooses which links to keep. Today: the simple rule (paper Algorithm 3, the m closest).
// The heuristic (Algorithm 4), which keeps links that point in different directions, goes next to it later.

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

}  // namespace vsearch
