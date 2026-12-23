// Python bindings for HnswIndex (pybind11). The module is a thin layer: it checks and converts numpy arrays, calls
// the C++ index, and packs results into numpy arrays. No search logic lives here.
//
// Input rule: vectors must be float32, C-contiguous and 2-D with `dim` columns. Anything else raises ValueError
// with the fix in the message, instead of being converted silently (a hidden copy, or float64 bytes read as
// floats). A batch is checked whole before any row is added, so a bad row leaves the index unchanged.
//
// Zero-copy and threads (session 3): inputs are read in place (the address C++ uses is exposed to the tests as
// _last_input_address); results are numpy-owned arrays filled in place. add and search release the GIL while the
// C++ runs, so other Python threads keep going. That removes the GIL's protection, so a reader-writer lock takes
// its place: any number of searches at once (search is const and borrows its own visited table), add alone. Order:
// release the GIL, then lock; nothing under the lock needs the GIL, so the two can't deadlock.
//
// Writers go first (turnstile): glibc's shared_mutex lets new readers in while a writer waits, so steady searches
// from a few threads kept an add waiting for minutes (found in session 3: 189 s for an add that takes 1 s alone).
// A writer holds turnstile_ while it waits for the lock; a reader passes through turnstile_ (lock, unlock) before
// taking its shared lock, so readers that arrive after a waiting writer queue behind it.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "vsearch/hnsw_index.hpp"
#include "vsearch/scalar_quantizer.hpp"

namespace py = pybind11;

namespace {

vsearch::Metric parse_metric(const std::string& name) {
  if (name == "l2") return vsearch::Metric::kL2;
  if (name == "ip") return vsearch::Metric::kInnerProduct;
  if (name == "cosine") return vsearch::Metric::kCosine;
  throw py::value_error("metric must be 'l2', 'ip' or 'cosine', got '" + name + "'");
}

std::string metric_name(vsearch::Metric metric) {
  switch (metric) {
    case vsearch::Metric::kL2:
      return "l2";
    case vsearch::Metric::kInnerProduct:
      return "ip";
    case vsearch::Metric::kCosine:
      return "cosine";
  }
  throw std::logic_error("unknown metric");
}

// File errors: vsearch::FormatError (a bad file) passes through to its registered Python class, vsearch.FormatError
// (a ValueError); any other std::runtime_error from save / load means the file couldn't be opened or written, which
// Python code expects as OSError. Called after the GIL is back (the release lives inside the try block).
[[noreturn]] void raise_file_error(const std::runtime_error& e) {
  PyErr_SetString(PyExc_OSError, e.what());
  throw py::error_already_set();
}

std::string dtype_name(const py::array& a) { return py::str(a.dtype()).cast<std::string>(); }

// A checked view of a float32, C-contiguous, 2-D array with `dim` columns: row i starts at data + i * dim.
struct Rows {
  const float* data;
  std::size_t count;
  std::size_t dim;
  std::span<const float> row(std::size_t i) const { return {data + i * dim, dim}; }
  std::span<const float> all() const { return {data, count * dim}; }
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

  // Wraps an index read from a file; its metric and parameters come from the file.
  explicit Index(vsearch::HnswIndex&& loaded) : metric_(metric_name(loaded.metric())), index_(std::move(loaded)) {}

  // Writes the binary format of ADR 0016 (the C++ save: path.tmp, then renamed over path). Takes the shared lock,
  // so searches go on and an add waits; the GIL is released for the file I/O.
  void save(const std::filesystem::path& path) const {
    try {
      py::gil_scoped_release release;
      std::shared_lock lock = read_lock();
      index_.save(path);
    } catch (const std::runtime_error& e) {  // save throws no FormatError: any failure is the file system's
      raise_file_error(e);
    }
  }

  // Reads a file written by save, from C++ or Python: every field, the checksum and all 8 graph rules are checked.
  // No lock: the new index is invisible to other threads until it is returned.
  static std::unique_ptr<Index> load(const std::filesystem::path& path) {
    try {
      std::unique_ptr<vsearch::HnswIndex> loaded;
      {
        py::gil_scoped_release release;
        loaded = std::make_unique<vsearch::HnswIndex>(vsearch::HnswIndex::load(path));
      }
      return std::make_unique<Index>(std::move(*loaded));
    } catch (const vsearch::FormatError&) {
      throw;
    } catch (const std::runtime_error& e) {
      raise_file_error(e);
    }
  }

  // Adds rows with the given ids, in order. Checks the whole batch first: shapes, ids (integers in [0, 2^63), unique
  // in the batch, not already present), finite values, and no all-zero row for cosine.
  // `ids` may be any array-like (a list, a range): pybind11 3 does not convert a list to a py::array argument, so
  // it is taken as an object and converted here. Vectors stay strict (float32, C-contiguous), so they are never copied.
  void add(const py::object& ids_obj, const py::array& vectors, std::size_t num_threads) {
    const Rows rows = checked_rows(vectors, index_.dim(), "vectors");
    last_input_.store(reinterpret_cast<std::uintptr_t>(rows.data));
    const py::array ids_in = py::array::ensure(ids_obj);
    if (!ids_in) throw py::value_error("ids must be an array of integers");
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

    py::gil_scoped_release release;     // no Python API from here on; `vectors` keeps the buffer alive
    std::unique_lock turn(turnstile_);  // readers arriving from now on wait
    std::unique_lock lock(mutex_);
    // Checked under the lock: checked before it, two threads could both pass and the second fail mid-batch.
    for (const vsearch::VectorId id : ids) {
      if (index_.contains(id)) throw std::invalid_argument("id " + std::to_string(id) + " is already in the index");
    }
    if (num_threads == 1) {  // in order, one by one: the classic build
      index_.reserve(index_.size() + rows.count);
      for (std::size_t i = 0; i < rows.count; ++i) index_.add(ids[i], rows.row(i));
    } else {  // linked on several threads (ADR 0025); 0 = one per hardware thread
      index_.add_many(ids, rows.all(), num_threads);
    }
  }

  // Returns (ids int64 [nq, k], distances float32 [nq, k]), closest first. Rows with fewer than k results (an index
  // smaller than k) are padded with id -1 and distance +inf.
  py::tuple search(const py::array& queries, std::size_t k, std::size_t ef, std::size_t num_threads) const {
    if (k == 0) throw py::value_error("k must be at least 1");
    const Rows rows = checked_rows(queries, index_.dim(), "queries");
    last_input_.store(reinterpret_cast<std::uintptr_t>(rows.data));
    // numpy allocates and owns the results; C++ writes straight into them.
    py::array_t<std::int64_t> ids({static_cast<py::ssize_t>(rows.count), static_cast<py::ssize_t>(k)});
    py::array_t<float> distances({static_cast<py::ssize_t>(rows.count), static_cast<py::ssize_t>(k)});
    std::int64_t* id_out = ids.mutable_data();
    float* dist_out = distances.mutable_data();
    {
      py::gil_scoped_release release;  // no Python API in this block
      std::shared_lock lock = read_lock();
      auto write = [&](std::size_t q, const std::vector<vsearch::SearchResult>& hits) {
        for (std::size_t j = 0; j < k; ++j) {
          const bool found = j < hits.size();
          id_out[q * k + j] = found ? static_cast<std::int64_t>(hits[j].id) : -1;
          dist_out[q * k + j] = found ? hits[j].distance : std::numeric_limits<float>::infinity();
        }
      };
      if (num_threads == 1) {
        for (std::size_t q = 0; q < rows.count; ++q) write(q, index_.search(rows.row(q), k, ef));
      } else {  // search_many on several threads (ADR 0024); 0 = one per hardware thread
        const auto all = index_.search_many(rows.all(), k, ef, num_threads);
        for (std::size_t q = 0; q < rows.count; ++q) write(q, all[q]);
      }
    }
    return py::make_tuple(ids, distances);
  }

  // Tombstone deletes (ADR 0033): returns how many of the ids were in the index (unknown or repeated ids count 0).
  // A writer, like add.
  std::size_t remove(const py::array& ids_in) {
    const char kind = ids_in.dtype().kind();
    if ((kind != 'i' && kind != 'u') || ids_in.ndim() != 1) {
      throw py::value_error("ids must be a 1-D integer array, got " + dtype_name(ids_in));
    }
    const auto converted = py::array_t<std::int64_t, py::array::forcecast>::ensure(ids_in);
    const auto v = converted.unchecked<1>();
    std::vector<vsearch::VectorId> ids;
    ids.reserve(static_cast<std::size_t>(v.shape(0)));
    for (py::ssize_t i = 0; i < v.shape(0); ++i) {
      if (v(i) < 0) throw py::value_error("ids must be >= 0, got " + std::to_string(v(i)));
      ids.push_back(static_cast<vsearch::VectorId>(v(i)));
    }
    py::gil_scoped_release release;
    std::unique_lock turn(turnstile_);
    std::unique_lock lock(mutex_);
    std::size_t removed = 0;
    for (const vsearch::VectorId id : ids) removed += index_.remove(id) ? 1 : 0;
    return removed;
  }

  std::size_t size() const {
    std::shared_lock lock = read_lock();  // an add may be running in another thread
    return index_.size();
  }
  std::uintptr_t last_input_address() const { return last_input_.load(); }
  std::size_t dim() const { return index_.dim(); }
  const std::string& metric() const { return metric_; }
  std::size_t m() const { return index_.params().m; }
  std::size_t ef_construction() const { return index_.params().ef_construction; }
  std::uint64_t seed() const { return index_.params().seed; }

  std::string repr() const {
    return "vsearch.Index(dim=" + std::to_string(dim()) + ", metric='" + metric_ + "', m=" + std::to_string(m()) +
           ", ef_construction=" + std::to_string(ef_construction()) + ", size=" + std::to_string(size()) + ")";
  }

 private:
  // Waits behind any writer that is already waiting (see the turnstile note at the top), then shares the lock.
  std::shared_lock<std::shared_mutex> read_lock() const {
    {
      std::lock_guard pass(turnstile_);
    }
    return std::shared_lock(mutex_);
  }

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
      // Named, so the converted array outlives the view: ensure() may return a new (converted) array, and a view
      // into a temporary would read freed memory (a session 2 bug, found in session 3).
      const auto converted = py::array_t<std::uint64_t, py::array::forcecast>::ensure(ids_in);
      const auto u = converted.unchecked<1>();
      for (std::size_t i = 0; i < count; ++i) {
        const std::uint64_t v = u(static_cast<py::ssize_t>(i));
        if (v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
          throw py::value_error("ids must be below 2^63 (results are int64), got " + std::to_string(v));
        }
        ids[i] = v;
      }
    } else {
      const auto converted = py::array_t<std::int64_t, py::array::forcecast>::ensure(ids_in);
      const auto s = converted.unchecked<1>();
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
    return ids;
  }

  std::string metric_;
  vsearch::HnswIndex index_;
  mutable std::shared_mutex mutex_;                    // searches shared, add exclusive
  mutable std::mutex turnstile_;                       // a waiting add holds it, so new searches queue behind
  mutable std::atomic<std::uintptr_t> last_input_{0};  // test hook: where C++ read the last input
};

// int8 scalar quantization (ADR 0030) for studies from Python: train on rows, encode rows to uint8 codes, decode.
class Quantizer {
 public:
  explicit Quantizer(vsearch::ScalarQuantizer q) : q_(std::move(q)) {}

  static Quantizer train(const py::array& vectors) {
    if (vectors.ndim() != 2 || vectors.shape(0) == 0) throw py::value_error("vectors must be 2-D (n, dim) with n >= 1");
    const Rows rows = checked_rows(vectors, static_cast<std::size_t>(vectors.shape(1)), "vectors");
    try {
      return Quantizer(vsearch::ScalarQuantizer::train(rows.all(), rows.dim));
    } catch (const std::invalid_argument& e) {
      throw py::value_error(e.what());
    }
  }

  // Returns (codes uint8 [n, dim], number of clamped values).
  py::tuple encode(const py::array& vectors) const {
    const Rows rows = checked_rows(vectors, q_.dim(), "vectors");
    py::array_t<std::uint8_t> codes({static_cast<py::ssize_t>(rows.count), static_cast<py::ssize_t>(rows.dim)});
    std::uint8_t* out = codes.mutable_data();
    std::size_t clamped = 0;
    try {
      py::gil_scoped_release release;
      for (std::size_t i = 0; i < rows.count; ++i) clamped += q_.encode(rows.row(i), {out + i * rows.dim, rows.dim});
    } catch (const std::invalid_argument& e) {
      throw py::value_error(e.what());
    }
    return py::make_tuple(codes, clamped);
  }

  py::array_t<float> decode(const py::array& codes_in) const {
    if (!codes_in.dtype().is(py::dtype::of<std::uint8_t>()) || codes_in.ndim() != 2 ||
        static_cast<std::size_t>(codes_in.shape(1)) != q_.dim() || (codes_in.flags() & py::array::c_style) == 0) {
      throw py::value_error("codes must be uint8, C-contiguous, 2-D (n, " + std::to_string(q_.dim()) + ")");
    }
    const std::size_t n = static_cast<std::size_t>(codes_in.shape(0)), dim = q_.dim();
    const auto* in = static_cast<const std::uint8_t*>(codes_in.data());
    py::array_t<float> out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(dim)});
    float* o = out.mutable_data();
    {
      py::gil_scoped_release release;
      for (std::size_t i = 0; i < n; ++i) q_.decode({in + i * dim, dim}, {o + i * dim, dim});
    }
    return out;
  }

  std::size_t dim() const { return q_.dim(); }
  py::array_t<float> lo() const { return py::array_t<float>(q_.dim(), q_.lo().data()); }
  py::array_t<float> step() const { return py::array_t<float>(q_.dim(), q_.step().data()); }

 private:
  vsearch::ScalarQuantizer q_;
};

}  // namespace

PYBIND11_MODULE(vsearch, m) {
  m.doc() = "HNSW approximate nearest-neighbour search (C++20), measured against brute force";
  // A bad index file is bad input: a ValueError subclass, so `except ValueError` catches it too.
  py::register_exception<vsearch::FormatError>(m, "FormatError", PyExc_ValueError);
  py::class_<Index>(m, "Index")
      .def(py::init<std::size_t, const std::string&, std::size_t, std::size_t, std::uint64_t>(), py::arg("dim"),
           py::arg("metric") = "l2", py::arg("m") = 16, py::arg("ef_construction") = 200, py::arg("seed") = 42)
      .def("add", &Index::add, py::arg("ids"), py::arg("vectors"), py::kw_only(), py::arg("num_threads") = 1,
           "Add float32 rows (n, dim) with integer ids (n,). The batch is checked whole first. num_threads: 1 adds "
           "in order (the same index every time); more links on that many threads (0: all hardware threads), "
           "which is faster and gives a slightly different, equally valid graph each time.")
      .def("search", &Index::search, py::arg("queries"), py::arg("k"), py::arg("ef") = 40, py::kw_only(),
           py::arg("num_threads") = 1,
           "Return (ids int64 [nq, k], distances float32 [nq, k]), closest first; padded with -1 / inf. "
           "num_threads > 1 splits the queries over threads (0: all hardware threads); answers are identical.")
      .def("save", &Index::save, py::arg("path"),
           "Write the index to path (str or os.PathLike) in the C++ format; C++ tools load the same file.")
      .def_static("load", &Index::load, py::arg("path"),
                  "Read an index saved by Index.save or by C++. Raises FormatError for a bad file, OSError if "
                  "it can't be opened.")
      .def("remove", &Index::remove, py::arg("ids"),
           "Delete vectors by id (tombstones: never returned again; memory not reclaimed). Returns how many were "
           "present. While any are deleted, save raises (format v1 has no deletion marks).")
      .def("__len__", &Index::size)
      .def("__repr__", &Index::repr)
      .def_property_readonly("dim", &Index::dim)
      .def_property_readonly("metric", &Index::metric)
      .def_property_readonly("m", &Index::m)
      .def_property_readonly("ef_construction", &Index::ef_construction)
      .def_property_readonly("seed", &Index::seed)
      .def_property_readonly("_last_input_address", &Index::last_input_address,
                             "Test hook: the address C++ read the last add / search input from (zero-copy proof).");
  py::class_<Quantizer>(m, "ScalarQuantizer",
                        "int8 scalar quantization (ADR 0030): per dimension, 255 equal steps over the training range.")
      .def_static("train", &Quantizer::train, py::arg("vectors"), "Learn each dimension's range from float32 rows.")
      .def("encode", &Quantizer::encode, py::arg("vectors"),
           "Return (codes uint8 [n, dim], clamped): clamped counts values more than half a step outside the range.")
      .def("decode", &Quantizer::decode, py::arg("codes"), "Return float32 [n, dim]: lo + code * step.")
      .def_property_readonly("dim", &Quantizer::dim)
      .def_property_readonly("lo", &Quantizer::lo)
      .def_property_readonly("step", &Quantizer::step);
}
