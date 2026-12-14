#pragma once

#include <span>

#include "vsearch/types.hpp"

namespace vsearch {

// Squared Euclidean distance. Smaller = closer. Both spans must have the same length.
float l2_squared(std::span<const float> a, std::span<const float> b);

// Inner product. Larger = closer (for unit vectors this is cosine similarity).
float inner_product(std::span<const float> a, std::span<const float> b);

// Distance under a metric, with the project's one convention: smaller = closer
// (squared L2, or the negated inner product).
inline float metric_distance(Metric metric, std::span<const float> a, std::span<const float> b) {
  return metric == Metric::kL2 ? l2_squared(a, b) : -inner_product(a, b);
}

}  // namespace vsearch
