#pragma once

// Private helper shared by the indexes: reject a vector of the wrong length or with NaN / infinity.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "vsearch/types.hpp"

namespace vsearch::detail {

inline void check_vector(std::span<const float> v, std::size_t dim, const char* what) {
  if (v.size() != dim) {
    throw std::invalid_argument(std::string(what) + " has " + std::to_string(v.size()) +
                                " values, the index has dimension " + std::to_string(dim));
  }
  if (!std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); })) {
    throw std::invalid_argument(std::string(what) + " contains NaN or infinity");
  }
}

// Checks `input` and returns the form the index stores and compares: the input itself, or for cosine a copy
// normalised to length 1 (written into `buffer`, which must outlive the result). The length is computed in double
// so large but finite values don't overflow. A zero vector has no direction: rejected for cosine.
inline std::span<const float> prepare(std::span<const float> input, std::size_t dim, Metric metric, const char* what,
                                      std::vector<float>& buffer) {
  check_vector(input, dim, what);
  if (metric != Metric::kCosine) return input;
  double sum = 0.0;
  for (const float x : input) sum += static_cast<double>(x) * static_cast<double>(x);
  if (sum == 0.0) throw std::invalid_argument(std::string(what) + " is all zeros: cosine needs a direction");
  const double inv = 1.0 / std::sqrt(sum);
  buffer.resize(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) buffer[i] = static_cast<float>(static_cast<double>(input[i]) * inv);
  return buffer;
}

}  // namespace vsearch::detail
