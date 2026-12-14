#pragma once

#include <cstdint>

namespace vsearch {

using VectorId = std::uint64_t;

enum class Metric {
  kL2,            // squared Euclidean distance
  kInnerProduct,  // reported as the negated inner product, so smaller is still closer
};

// One search hit. Lower distance = closer, for every metric.
struct SearchResult {
  VectorId id;
  float distance;

  friend bool operator==(const SearchResult&, const SearchResult&) = default;
};

}  // namespace vsearch
