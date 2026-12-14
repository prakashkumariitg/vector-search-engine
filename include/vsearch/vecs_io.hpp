#pragma once

// Readers and writers for the .fvecs / .ivecs formats used by the standard ANN datasets (SIFT, GIST).
// Each row is: int32 d, then d values (float32 in .fvecs, int32 in .ivecs). No file header; little-endian.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <vector>

namespace vsearch {

// rows x dim values in one contiguous row-major buffer.
template <typename T>
struct Matrix {
  std::size_t rows = 0;
  std::size_t dim = 0;
  std::vector<T> values;

  std::span<const T> row(std::size_t i) const { return {values.data() + i * dim, dim}; }
};

using FloatMatrix = Matrix<float>;
using IntMatrix = Matrix<std::int32_t>;

inline constexpr std::size_t kAllRows = std::numeric_limits<std::size_t>::max();

// Reads up to max_rows rows. Throws std::runtime_error, naming the file and the row, if the file can't be
// opened, a row is cut short, a row's d differs from the first row's, or d is not in 1..65536.
// An empty file gives 0 rows and dim 0.
FloatMatrix read_fvecs(const std::filesystem::path& path, std::size_t max_rows = kAllRows);
IntMatrix read_ivecs(const std::filesystem::path& path, std::size_t max_rows = kAllRows);

// Writes every row. Throws std::runtime_error if the file can't be written, or std::invalid_argument if
// dim is 0 or values.size() != rows * dim.
void write_fvecs(const std::filesystem::path& path, const FloatMatrix& m);
void write_ivecs(const std::filesystem::path& path, const IntMatrix& m);

}  // namespace vsearch
