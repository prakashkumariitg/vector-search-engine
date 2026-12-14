#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "vsearch/types.hpp"
#include "vsearch/vecs_io.hpp"

namespace vsearch {

// recall@k for one query: |first k of found  ∩  first k of truth| / k. Order inside the top k doesn't matter.
// A returned id counts at most once, so an index that repeats an id gets no extra credit.
// If found has fewer than k ids, the missing ones count as misses. Throws std::invalid_argument if k is 0
// or larger than truth.size().
double recall_at_k(std::span<const VectorId> found, std::span<const std::int32_t> truth, std::size_t k);

// Mean of the per-query recall@k. results[q] is the search result for query q; truth row q is its
// ground truth. Throws std::invalid_argument if the query counts differ or k is invalid.
double mean_recall_at_k(const std::vector<std::vector<SearchResult>>& results, const IntMatrix& truth,
                        std::size_t k);

}  // namespace vsearch
