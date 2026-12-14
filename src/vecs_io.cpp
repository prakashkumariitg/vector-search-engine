#include "vsearch/vecs_io.hpp"

#include <algorithm>
#include <bit>
#include <fstream>
#include <stdexcept>
#include <string>

namespace vsearch {

static_assert(std::endian::native == std::endian::little,
              "fvecs/ivecs are little-endian; reading them on a big-endian CPU needs byte swapping");
static_assert(sizeof(float) == 4, "fvecs stores 4-byte floats");

namespace {

constexpr std::int32_t kMaxDim = 65536;  // far above any real dataset; stops garbage from allocating gigabytes

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& what) {
  throw std::runtime_error(path.string() + ": " + what);
}

template <typename T>
Matrix<T> read_vecs(const std::filesystem::path& path, std::size_t max_rows) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail(path, "cannot open file");

  Matrix<T> m;
  while (m.rows < max_rows) {
    std::int32_t d = 0;
    in.read(reinterpret_cast<char*>(&d), sizeof d);
    const auto got = in.gcount();
    if (got == 0) break;  // clean end of file, between rows
    const std::string where = "row " + std::to_string(m.rows);
    if (got != sizeof d) fail(path, where + ": file ends inside the dimension field (truncated?)");
    if (d <= 0 || d > kMaxDim) fail(path, where + ": dimension " + std::to_string(d) + " is not in 1.." +
                                              std::to_string(kMaxDim) + " (wrong format or corrupt?)");
    const auto dim = static_cast<std::size_t>(d);
    if (m.rows == 0) {
      m.dim = dim;
      // Reserve once from the file size, instead of growing the buffer row by row.
      std::error_code ec;
      const auto bytes = std::filesystem::file_size(path, ec);
      if (!ec) {
        const std::size_t expected_rows = static_cast<std::size_t>(bytes) / (sizeof d + dim * sizeof(T));
        m.values.reserve(std::min(expected_rows, max_rows) * dim);
      }
    } else if (dim != m.dim) {
      fail(path, where + ": dimension " + std::to_string(dim) + ", but row 0 has " + std::to_string(m.dim));
    }

    // Read the row straight into its place in the contiguous buffer.
    const std::size_t offset = m.values.size();
    m.values.resize(offset + dim);
    const auto want = static_cast<std::streamsize>(dim * sizeof(T));
    in.read(reinterpret_cast<char*>(m.values.data() + offset), want);
    if (in.gcount() != want) {
      fail(path, where + ": expected " + std::to_string(want) + " bytes of values, got " +
                     std::to_string(in.gcount()) + " (truncated?)");
    }
    ++m.rows;
  }
  if (in.bad()) fail(path, "read error");
  return m;
}

template <typename T>
void write_vecs(const std::filesystem::path& path, const Matrix<T>& m) {
  if (m.dim == 0 || m.dim > static_cast<std::size_t>(kMaxDim)) {
    throw std::invalid_argument("dimension must be in 1.." + std::to_string(kMaxDim));
  }
  if (m.values.size() != m.rows * m.dim) {
    throw std::invalid_argument("values.size() is not rows * dim");
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) fail(path, "cannot open file for writing");
  const auto d = static_cast<std::int32_t>(m.dim);
  for (std::size_t i = 0; i < m.rows; ++i) {
    out.write(reinterpret_cast<const char*>(&d), sizeof d);
    out.write(reinterpret_cast<const char*>(m.values.data() + i * m.dim),
              static_cast<std::streamsize>(m.dim * sizeof(T)));
  }
  out.flush();
  if (!out) fail(path, "write failed");
}

}  // namespace

FloatMatrix read_fvecs(const std::filesystem::path& path, std::size_t max_rows) {
  return read_vecs<float>(path, max_rows);
}
IntMatrix read_ivecs(const std::filesystem::path& path, std::size_t max_rows) {
  return read_vecs<std::int32_t>(path, max_rows);
}
void write_fvecs(const std::filesystem::path& path, const FloatMatrix& m) { write_vecs(path, m); }
void write_ivecs(const std::filesystem::path& path, const IntMatrix& m) { write_vecs(path, m); }

}  // namespace vsearch
