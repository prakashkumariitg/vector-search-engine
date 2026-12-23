#include "vsearch/scalar_quantizer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace vsearch {

namespace {

void check_size(std::size_t got, std::size_t want, const char* what) {
  if (got != want) {
    throw std::invalid_argument(std::string(what) + " has " + std::to_string(got) + " values, the quantizer has " +
                                std::to_string(want) + " dimensions");
  }
}

}  // namespace

ScalarQuantizer ScalarQuantizer::train(std::span<const float> vectors, std::size_t dim) {
  if (dim == 0) throw std::invalid_argument("dimension must be at least 1");
  if (vectors.empty() || vectors.size() % dim != 0) {
    throw std::invalid_argument("training needs at least one whole vector of " + std::to_string(dim) + " values");
  }
  std::vector<float> lo(vectors.begin(), vectors.begin() + static_cast<std::ptrdiff_t>(dim));
  std::vector<float> hi = lo;
  for (std::size_t i = 0; i < vectors.size(); ++i) {
    const float x = vectors[i];
    if (!std::isfinite(x)) throw std::invalid_argument("training vectors contain NaN or infinity");
    const std::size_t d = i % dim;
    lo[d] = std::min(lo[d], x);
    hi[d] = std::max(hi[d], x);
  }
  std::vector<float> step(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    step[d] = (hi[d] - lo[d]) / static_cast<float>(kMaxCode);
    if (!std::isfinite(step[d])) throw std::invalid_argument("a dimension's range overflows a float");
  }
  return ScalarQuantizer(std::move(lo), std::move(step));
}

ScalarQuantizer::ScalarQuantizer(std::vector<float> lo, std::vector<float> step)
    : lo_(std::move(lo)), step_(std::move(step)) {
  if (lo_.empty()) throw std::invalid_argument("dimension must be at least 1");
  check_size(step_.size(), lo_.size(), "step");
  for (std::size_t d = 0; d < lo_.size(); ++d) {
    if (!std::isfinite(lo_[d]) || !std::isfinite(step_[d]) || step_[d] < 0.0f) {
      throw std::invalid_argument("lo and step must be finite and step >= 0 (dimension " + std::to_string(d) + ")");
    }
  }
}

std::size_t ScalarQuantizer::encode(std::span<const float> vector, std::span<std::uint8_t> code) const {
  check_size(vector.size(), dim(), "vector");
  check_size(code.size(), dim(), "code");
  std::size_t clamped = 0;
  for (std::size_t d = 0; d < dim(); ++d) {
    const float x = vector[d];
    if (!std::isfinite(x)) throw std::invalid_argument("vector contains NaN or infinity");
    if (step_[d] == 0.0f) {  // one value in training: everything maps to it
      code[d] = 0;
      if (x != lo_[d]) ++clamped;
      continue;
    }
    const float q = std::round((x - lo_[d]) / step_[d]);
    if (q < 0.0f || q > static_cast<float>(kMaxCode)) ++clamped;
    code[d] = static_cast<std::uint8_t>(std::clamp(q, 0.0f, static_cast<float>(kMaxCode)));
  }
  return clamped;
}

void ScalarQuantizer::decode(std::span<const std::uint8_t> code, std::span<float> out) const {
  check_size(code.size(), dim(), "code");
  check_size(out.size(), dim(), "out");
  for (std::size_t d = 0; d < dim(); ++d) out[d] = lo_[d] + static_cast<float>(code[d]) * step_[d];
}

float ScalarQuantizer::l2_squared(std::span<const float> query, std::span<const std::uint8_t> code) const {
  float sum = 0.0f;
  for (std::size_t d = 0; d < lo_.size(); ++d) {
    const float diff = query[d] - (lo_[d] + static_cast<float>(code[d]) * step_[d]);
    sum += diff * diff;
  }
  return sum;
}

}  // namespace vsearch
