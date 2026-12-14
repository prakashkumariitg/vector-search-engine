#include "vsearch/distance.hpp"

#include <cassert>
#include <cstddef>

namespace vsearch {

float l2_squared(std::span<const float> a, std::span<const float> b) {
  assert(a.size() == b.size());
  float sum = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const float d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

float inner_product(std::span<const float> a, std::span<const float> b) {
  assert(a.size() == b.size());
  float sum = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

}  // namespace vsearch
