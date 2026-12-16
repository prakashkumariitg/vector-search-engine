#pragma once

// Random top levels for HNSW nodes (paper section 4): level = floor(-ln(U) * mL), U in (0, 1], mL = 1/ln(M).
// P(level >= l) = M^-l, so each layer holds about 1/M of the layer below.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>

namespace vsearch {

class LevelGenerator {
 public:
  // Throws std::invalid_argument if m < 2 (ln(1) = 0 would make mL infinite).
  LevelGenerator(std::size_t m, std::uint64_t seed) : ml_(0.0), engine_(seed) {
    if (m < 2) throw std::invalid_argument("m must be at least 2 for random levels");
    ml_ = 1.0 / std::log(static_cast<double>(m));
  }

  int next() {
    ++draws_;
    return static_cast<int>(-std::log(unit_from_bits(engine_())) * ml_);
  }

  // How many levels have been drawn, and a way to skip that many: a loaded index records draws() in its file and
  // calls skip(draws) on load, so the next add continues the same random stream as if it had never been saved.
  std::uint64_t draws() const { return draws_; }
  void skip(std::uint64_t n) {
    engine_.discard(n);
    draws_ += n;
  }

  // Maps 64 random bits to U in (0, 1]: the top 53 bits (a double's precision) give [0, 1), and 1 - that
  // gives (0, 1], so ln(U) is never ln(0). Smallest U = 2^-53, so the level is at most 36.7 * mL (13 for M = 16).
  // Built from raw bits, not std::uniform_real_distribution: the engine's output is fixed by the C++ standard,
  // a distribution's isn't (GCC and MSVC may differ), and levels must match on every compiler.
  static double unit_from_bits(std::uint64_t bits) {
    return 1.0 - static_cast<double>(bits >> 11) * 0x1.0p-53;
  }

  double ml() const { return ml_; }

 private:
  double ml_;
  std::mt19937_64 engine_;
  std::uint64_t draws_ = 0;
};

}  // namespace vsearch
