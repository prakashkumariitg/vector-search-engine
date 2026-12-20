// Builds an HnswIndex from an .fvecs file and writes its answers for a query file. The Python tests compare the
// Python module's results with these, exactly: same code, same input, same seed, so any difference is a binding
// bug (an offset, a wrong id, a lost row). Ids are the row numbers 0..n-1. Missing results are padded with id -1
// and distance +inf, as the Python module does.
//
//   vsearch_reference BASE.fvecs QUERIES.fvecs OUT_PREFIX METRIC M EF_CONSTRUCTION SEED K EF [SAVE_PATH]
//   METRIC: l2 | ip | cosine. Writes OUT_PREFIX.ids.ivecs and OUT_PREFIX.dist.fvecs, one row per query; with
//   SAVE_PATH, also saves the index there (the parity tests compare it byte for byte with a Python-saved file).

#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include "vsearch/hnsw_index.hpp"
#include "vsearch/vecs_io.hpp"

namespace {

vsearch::Metric parse_metric(const std::string& name) {
  if (name == "l2") return vsearch::Metric::kL2;
  if (name == "ip") return vsearch::Metric::kInnerProduct;
  if (name == "cosine") return vsearch::Metric::kCosine;
  throw std::invalid_argument("unknown metric " + name);
}

std::size_t to_size(const char* text) { return static_cast<std::size_t>(std::stoull(text)); }

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 10 && argc != 11) {
    std::fprintf(stderr,
                 "usage: vsearch_reference BASE.fvecs QUERIES.fvecs OUT_PREFIX METRIC M EF_CONSTRUCTION "
                 "SEED K EF [SAVE_PATH]\n");
    return 2;
  }
  const auto base = vsearch::read_fvecs(argv[1]);
  const auto queries = vsearch::read_fvecs(argv[2]);
  const std::string out = argv[3];
  const std::size_t k = to_size(argv[8]);
  const std::size_t ef = to_size(argv[9]);

  vsearch::HnswIndex index(base.dim, parse_metric(argv[4]),
                           vsearch::HnswParams{.m = to_size(argv[5]),
                                               .ef_construction = to_size(argv[6]),
                                               .seed = static_cast<std::uint64_t>(std::stoull(argv[7]))});
  for (std::size_t i = 0; i < base.rows; ++i) index.add(i, base.row(i));
  if (argc == 11) index.save(argv[10]);

  vsearch::IntMatrix ids{.rows = queries.rows, .dim = k, .values = {}};
  vsearch::FloatMatrix dist{.rows = queries.rows, .dim = k, .values = {}};
  ids.values.assign(queries.rows * k, -1);
  dist.values.assign(queries.rows * k, std::numeric_limits<float>::infinity());
  for (std::size_t q = 0; q < queries.rows; ++q) {
    const auto hits = index.search(queries.row(q), k, ef);
    for (std::size_t j = 0; j < hits.size(); ++j) {
      ids.values[q * k + j] = static_cast<std::int32_t>(hits[j].id);
      dist.values[q * k + j] = hits[j].distance;
    }
  }
  vsearch::write_ivecs(out + ".ids.ivecs", ids);
  vsearch::write_fvecs(out + ".dist.fvecs", dist);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
