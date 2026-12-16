#pragma once

#include <cstdint>

namespace vsearch {

using VectorId = std::uint64_t;

enum class Metric {
  kL2,            // squared Euclidean distance
  kInnerProduct,  // reported as the negated inner product, so smaller is still closer
  kCosine,        // vectors normalised to length 1 on add and query; reported as 1 - cosine, in [0, 2] (ADR 0013)
};

// One search hit. Lower distance = closer, for every metric.
struct SearchResult {
  VectorId id;
  float distance;

  friend bool operator==(const SearchResult&, const SearchResult&) = default;
};

// The one ordering every index uses: "a is a better hit than b" = closer, or as close with a smaller id.
// Equal distances ordered by id make every result deterministic and comparable across indexes.
inline bool closer(const SearchResult& a, const SearchResult& b) {
  if (a.distance != b.distance) return a.distance < b.distance;
  return a.id < b.id;
}

}  // namespace vsearch
