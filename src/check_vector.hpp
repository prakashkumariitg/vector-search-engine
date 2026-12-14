#pragma once

// Private helper shared by the indexes: reject a vector of the wrong length or with NaN / infinity.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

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

}  // namespace vsearch::detail
