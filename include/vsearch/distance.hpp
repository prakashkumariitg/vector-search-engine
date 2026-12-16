#pragma once

#include <span>

#include "vsearch/types.hpp"

namespace vsearch {

// Squared Euclidean distance. Smaller = closer. Both spans must have the same length.
float l2_squared(std::span<const float> a, std::span<const float> b);

// Inner product. Larger = closer (for unit vectors this is cosine similarity).
float inner_product(std::span<const float> a, std::span<const float> b);

// Distance under a metric, with the project's one convention: smaller = closer
// (squared L2; the negated inner product; 1 - cosine, which assumes both vectors are already normalised).
inline float metric_distance(Metric metric, std::span<const float> a, std::span<const float> b) {
  switch (metric) {
    case Metric::kL2:
      return l2_squared(a, b);
    case Metric::kInnerProduct:
      return -inner_product(a, b);
    case Metric::kCosine:
      return 1.0f - inner_product(a, b);
  }
  return 0.0f;  // unreachable: every enumerator is handled above
}

}  // namespace vsearch
