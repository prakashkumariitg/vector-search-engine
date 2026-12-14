#pragma once

#include <span>

namespace vsearch {

// Squared Euclidean distance. Smaller = closer. Both spans must have the same length.
float l2_squared(std::span<const float> a, std::span<const float> b);

// Inner product. Larger = closer (for unit vectors this is cosine similarity).
float inner_product(std::span<const float> a, std::span<const float> b);

}  // namespace vsearch
