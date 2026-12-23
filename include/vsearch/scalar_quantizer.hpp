#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vsearch {

// int8 scalar quantization (B8, ADR 0030). Each dimension's range [lo, hi] is learnt from training vectors and split
// into 255 equal steps; a value is stored as one byte, the nearest step: code = round((x - lo) / step), decoded as
// lo + code * step. Within the range the error is at most step / 2. A value further out than half a step is clamped
// to 0 or 255; encode counts those, because many of them mean the training range no longer fits the data.
// A dimension with one value everywhere (hi == lo) gets step 0: every code is 0 and decodes to lo exactly.
class ScalarQuantizer {
 public:
  static constexpr int kMaxCode = 255;

  // Learns lo and hi per dimension from `vectors` (n * dim floats, row after row). Throws std::invalid_argument if
  // dim is 0, vectors.size() isn't a positive multiple of dim, a value isn't finite, or a range overflows a float.
  static ScalarQuantizer train(std::span<const float> vectors, std::size_t dim);

  // From known parameters (one lo and one step per dimension). Throws std::invalid_argument if the sizes differ or
  // are 0, or a lo / step isn't finite, or a step is negative.
  ScalarQuantizer(std::vector<float> lo, std::vector<float> step);

  // Writes dim() codes into `code`. Returns how many values were clamped (further than step / 2 outside the range).
  // Throws std::invalid_argument if a size isn't dim() or a value isn't finite.
  std::size_t encode(std::span<const float> vector, std::span<std::uint8_t> code) const;
  // Writes the dim() decoded values into `out`. Throws std::invalid_argument if a size isn't dim().
  void decode(std::span<const std::uint8_t> code, std::span<float> out) const;
  // Squared L2 between a float vector (a query) and a stored code, as if the code were decoded first:
  // sum over d of (query[d] - (lo[d] + code[d] * step[d]))^2. Asymmetric: only the stored side is approximate.
  // Runs the active distance kernel (AVX2 or scalar, ADR 0023) and is bit-identical to l2_squared(query, decoded).
  // Sizes are not checked here (hot path); callers pass dim() of each.
  float l2_squared(std::span<const float> query, std::span<const std::uint8_t> code) const;

  std::size_t dim() const { return lo_.size(); }
  std::span<const float> lo() const { return lo_; }
  std::span<const float> step() const { return step_; }

 private:
  std::vector<float> lo_;
  std::vector<float> step_;
};

}  // namespace vsearch
