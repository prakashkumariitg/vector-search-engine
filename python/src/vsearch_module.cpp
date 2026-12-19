// Python bindings for HnswIndex (pybind11). The module is a thin layer: it checks and converts numpy arrays, calls
// the C++ index, and packs results into numpy arrays. No search logic lives here.
//
// Input rule: vectors must be float32, C-contiguous and 2-D with `dim` columns. Anything else raises ValueError
// with the fix in the message, instead of being converted silently (a hidden copy, or float64 bytes read as
// floats). A batch is checked whole before any row is added, so a bad row leaves the index unchanged.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "vsearch/hnsw_index.hpp"

namespace py = pybind11;

namespace {

vsearch::Metric parse_metric(const std::string& name) {
  if (name == "l2") return vsearch::Metric::kL2;
  if (name == "ip") return vsearch::Metric::kInnerProduct;
  if (name == "cosine") return vsearch::Metric::kCosine;
  throw py::value_error("metric must be 'l2', 'ip' or 'cosine', got '" + name + "'");
}

std::string dtype_name(const py::array& a) { return py::str(a.dtype()).cast<std::string>(); }

// A checked view of a float32, C-contiguous, 2-D array with `dim` columns: row i starts at data + i * dim.
struct Rows {
  const float* data;
  std::size_t count;
  std::size_t dim;
  std::span<const float> row(std::size_t i) const { return {data + i * dim, dim}; }
};

Rows checked_rows(const py::array& a, std::size_t dim, const std::string& what) {
  if (!a.dtype().is(py::dtype::of<float>())) {
    throw py::value_error(what + " must be float32, got " + dtype_name(a) + "; use np.asarray(" + what +
                          ", dtype=np.float32)");
  }
  if (a.ndim() != 2) {
    throw py::value_error(what + " must be 2-D (n, " + std::to_string(dim) + "), got " + std::to_string(a.ndim()) +
                          "-D; for one vector use " + what + ".reshape(1, -1)");
  }
  if (static_cast<std::size_t>(a.shape(1)) != dim) {
    throw py::value_error(what + " must have " + std::to_string(dim) + " columns (the index's dim), got " +
                          std::to_string(a.shape(1)));
  }
  if ((a.flags() & py::array::c_style) == 0) {
    throw py::value_error(what + " must be C-contiguous (rows stored one after another); use np.ascontiguousarray(" +
                          what + ")");
  }
  return {static_cast<const float*>(a.data()), static_cast<std::size_t>(a.shape(0)), dim};
}

class Index {
 public:
  Index(std::size_t dim, const std::string& metric, std::size_t m, std::size_t ef_construction, std::uint64_t seed)
      : metric_(metric),
        index_(dim, parse_metric(metric),
               vsearch::HnswParams{.m = m, .ef_construction = ef_construction, .seed = seed}) {}

  // Adds rows with the given ids, in order. Checks the whole batch first: shapes, ids (integers in [0, 2^63), unique
  // in the batch, not already present), finite values, and no all-zero row for cosine.
  void add(const py::array& ids_in, const py::array& vectors) {
    const Rows rows = checked_rows(vectors, index_.dim(), "vectors");
    const std::vector<vsearch::VectorId> ids = checked_ids(ids_in, rows.count);
    for (std::size_t i = 0; i < rows.count; ++i) {
      double norm2 = 0.0;
      for (const float x : rows.row(i)) {
        if (!std::isfinite(x))
          throw py::value_error("vectors row " + std::to_string(i) + " has a NaN or infinite value");
        norm2 += static_cast<double>(x) * static_cast<double>(x);
      }
      if (metric_ == "cosine" && norm2 == 0.0) {
        throw py::value_error("vectors row " + std::to_string(i) + " is all zeros: cosine needs a direction");
      }
    }
    index_.reserve(index_.size() + rows.count);
    for (std::size_t i = 0; i < rows.count; ++i) index_.add(ids[i], rows.row(i));
  }

  // Returns (ids int64 [nq, k], distances float32 [nq, k]), closest first. Rows with fewer than k results (an index
  // smaller than k) are padded with id -1 and distance +inf.
  py::tuple search(const py::array& queries, std::size_t k, std::size_t ef) const {
    if (k == 0) throw py::value_error("k must be at least 1");
    const Rows rows = checked_rows(queries, index_.dim(), "queries");
    const auto nq = static_cast<py::ssize_t>(rows.count);
    const auto kk = static_cast<py::ssize_t>(k);
    py::array_t<std::int64_t> ids({nq, kk});
    py::array_t<float> distances({nq, kk});
    auto id_out = ids.mutable_unchecked<2>();
    auto dist_out = distances.mutable_unchecked<2>();
    for (py::ssize_t q = 0; q < nq; ++q) {
      const auto hits = index_.search(rows.row(static_cast<std::size_t>(q)), k, ef);
      for (py::ssize_t j = 0; j < kk; ++j) {
        const bool found = static_cast<std::size_t>(j) < hits.size();
        id_out(q, j) = found ? static_cast<std::int64_t>(hits[static_cast<std::size_t>(j)].id) : -1;
        dist_out(q, j) = found ? hits[static_cast<std::size_t>(j)].distance : std::numeric_limits<float>::infinity();
      }
    }
    return py::make_tuple(ids, distances);
  }

  std::size_t size() const { return index_.size(); }
  std::size_t dim() const { return index_.dim(); }
  const std::string& metric() const { return metric_; }
  std::size_t m() const { return index_.params().m; }
  std::size_t ef_construction() const { return index_.params().ef_construction; }

  std::string repr() const {
    return "vsearch.Index(dim=" + std::to_string(dim()) + ", metric='" + metric_ + "', m=" + std::to_string(m()) +
           ", ef_construction=" + std::to_string(ef_construction()) + ", size=" + std::to_string(size()) + ")";
  }

 private:
  std::vector<vsearch::VectorId> checked_ids(const py::array& ids_in, std::size_t count) const {
    const char kind = ids_in.dtype().kind();
    if (kind != 'i' && kind != 'u') {
      throw py::value_error("ids must be integers, got " + dtype_name(ids_in));
    }
    if (ids_in.ndim() != 1 || static_cast<std::size_t>(ids_in.shape(0)) != count) {
      throw py::value_error("ids must be 1-D with one id per vector row (" + std::to_string(count) + ")");
    }
    std::vector<vsearch::VectorId> ids(count);
    if (kind == 'u') {
      const auto u = py::array_t<std::uint64_t, py::array::forcecast>::ensure(ids_in).unchecked<1>();
      for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t v = u(static_cast<py::ssize_t>(i));
        if (v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
          throw py::value_error("ids must be below 2^63 (results are int64), got " + std::to_string(v));
        }
        ids[i] = v;
      }
    } else {
      const auto s = py::array_t<std::int64_t, py::array::forcecast>::ensure(ids_in).unchecked<1>();
      for (std::size_t i = 0; i < count; ++i) {
        const std::int64_t v = s(static_cast<py::ssize_t>(i));
        if (v < 0) throw py::value_error("ids must be >= 0, got " + std::to_string(v));
        ids[i] = static_cast<vsearch::VectorId>(v);
      }
    }
    std::vector<vsearch::VectorId> sorted = ids;
    std::sort(sorted.begin(), sorted.end());
    if (const auto dup = std::adjacent_find(sorted.begin(), sorted.end()); dup != sorted.end()) {
      throw py::value_error("id " + std::to_string(*dup) + " appears twice in this batch");
    }
    for (const vsearch::VectorId id : ids) {
      if (index_.contains(id)) throw py::value_error("id " + std::to_string(id) + " is already in the index");
    }
    return ids;
  }

  std::string metric_;
  vsearch::HnswIndex index_;
};

}  // namespace

PYBIND11_MODULE(vsearch, m) {
  m.doc() = "HNSW approximate nearest-neighbour search (C++20), measured against brute force";
  py::class_<Index>(m, "Index")
      .def(py::init<std::size_t, const std::string&, std::size_t, std::size_t, std::uint64_t>(), py::arg("dim"),
           py::arg("metric") = "l2", py::arg("m") = 16, py::arg("ef_construction") = 200, py::arg("seed") = 42)
      .def("add", &Index::add, py::arg("ids"), py::arg("vectors"),
           "Add float32 rows (n, dim) with integer ids (n,). The batch is checked whole first.")
      .def("search", &Index::search, py::arg("queries"), py::arg("k"), py::arg("ef") = 40,
           "Return (ids int64 [nq, k], distances float32 [nq, k]), closest first; padded with -1 / inf.")
      .def("__len__", &Index::size)
      .def("__repr__", &Index::repr)
      .def_property_readonly("dim", &Index::dim)
      .def_property_readonly("metric", &Index::metric)
      .def_property_readonly("m", &Index::m)
      .def_property_readonly("ef_construction", &Index::ef_construction);
}
