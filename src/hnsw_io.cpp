// Binary save / load for HnswIndex (ADR 0016). The layout is documented next to save() in hnsw_index.hpp.
//
// Writing: the whole file is built in memory, the checksum appended, then written in one call.
// Reading: the whole file is read into memory, then parsed with a cursor that checks every read against the bytes
// left. Counts are checked against the file length BEFORE anything is allocated from them, so a corrupt or hostile
// count can't ask for gigabytes. Parsing never follows a link: links are only stored, and check() (all 8 rules)
// judges them once everything is in place.

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <system_error>
#include <vector>

#include "vsearch/hnsw_index.hpp"

namespace vsearch {

namespace {

constexpr unsigned char kMagic[8] = {0x89, 'V', 'S', 'H', '\r', '\n', 0x1A, '\n'};
constexpr std::size_t kHeaderBytes = 96;
constexpr std::size_t kChecksumBytes = 8;
constexpr std::uint32_t kNoEntry = 0xFFFFFFFFu;
// The level generator can't go above 36.7 / ln(M) (53 for M = 2); anything taller is corruption.
constexpr std::uint32_t kMaxLevel = 64;

// FNV-1a, 64-bit: simple and fast enough (about 1 ns per byte). It detects accidental damage, not tampering.
std::uint64_t fnv1a(const unsigned char* data, std::size_t size) {
  std::uint64_t h = 0xcbf29ce484222325ull;
  for (std::size_t i = 0; i < size; ++i) {
    h ^= data[i];
    h *= 0x100000001b3ull;
  }
  return h;
}

// Appends little-endian bytes whatever the host's byte order: each byte is cut out with a shift.
class Writer {
 public:
  void bytes(const unsigned char* p, std::size_t n) { out_.insert(out_.end(), p, p + n); }
  void u32(std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out_.push_back(static_cast<unsigned char>(v >> (8 * i)));
  }
  void u64(std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out_.push_back(static_cast<unsigned char>(v >> (8 * i)));
  }
  void f32(float v) { u32(std::bit_cast<std::uint32_t>(v)); }
  void reserve(std::size_t n) { out_.reserve(n); }
  std::vector<unsigned char>& data() { return out_; }

 private:
  std::vector<unsigned char> out_;
};

// Reads little-endian values from a byte buffer. Every read checks the bytes left first; running out throws a
// FormatError naming the byte offset and what was being read.
class Reader {
 public:
  Reader(const unsigned char* data, std::size_t size) : data_(data), size_(size) {}

  std::size_t pos() const { return pos_; }
  std::size_t left() const { return size_ - pos_; }

  // Throws unless n more bytes are available. `what` is a callable so the message is only built on failure.
  template <typename What>
  void need(std::size_t n, What&& what) const {
    if (n > left()) {
      throw FormatError("file ends early at byte " + std::to_string(pos_) + " while reading " + what() + " (needs " +
                        std::to_string(n) + " bytes, " + std::to_string(left()) + " left)");
    }
  }
  void need(std::size_t n, const char* what) const {
    need(n, [what] { return std::string(what); });
  }

  std::uint32_t u32() {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(data_[pos_ + static_cast<std::size_t>(i)]) << (8 * i);
    pos_ += 4;
    return v;
  }
  std::uint64_t u64() {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(data_[pos_ + static_cast<std::size_t>(i)]) << (8 * i);
    pos_ += 8;
    return v;
  }
  float f32() { return std::bit_cast<float>(u32()); }
  const unsigned char* here() const { return data_ + pos_; }
  void skip(std::size_t n) { pos_ += n; }

 private:
  const unsigned char* data_;
  std::size_t size_;
  std::size_t pos_ = 0;
};

std::vector<unsigned char> read_all(std::istream& in) {
  std::vector<unsigned char> bytes;
  in.seekg(0, std::ios::end);
  const auto end = in.tellg();
  if (in && end >= 0) {  // seekable: one read of the known size
    in.seekg(0, std::ios::beg);
    bytes.resize(static_cast<std::size_t>(end));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (static_cast<std::size_t>(in.gcount()) != bytes.size()) throw std::runtime_error("could not read the index");
  } else {  // a pipe or similar: read until the end
    in.clear();
    bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  return bytes;
}

}  // namespace

void HnswIndex::save(std::ostream& out) const {
  require_floats("save");
  require_no_deletions();
  const std::size_t n = node_count();
  // The exact file size, reserved up front: growing by doubling would briefly hold the old and the new buffer
  // (on SIFT-1M a 588 MiB file raised the process peak by ~430 MiB). Checked against the bytes written below.
  std::size_t expected = sizeof kMagic + 6 * 4 + 8 * 8 + 8;  // header: 6 u32 and 8 u64 fields; checksum
  expected += n * (8 + 4) + data_.size() * 4;                // ids and levels; vectors
  for (NodeId node = 0; node < n; ++node) {
    for (int layer = 0; layer <= graph_.level(node); ++layer) expected += 4 + 4 * graph_.links(node, layer).size();
  }
  Writer w;
  w.reserve(expected);
  w.bytes(kMagic, sizeof kMagic);
  w.u32(kFormatVersion);
  w.u32(static_cast<std::uint32_t>(metric_));
  w.u64(dim_);
  w.u64(params_.m);
  w.u64(params_.max_degree);
  w.u64(params_.max_degree0);
  w.u64(params_.ef_construction);
  w.u64(params_.seed);
  w.u32(params_.selection == Selection::kSimple ? 1u : 0u);
  w.u32(params_.keep_pruned ? 1u : 0u);
  w.u64(levels_.draws());
  w.u64(n);
  w.u32(n == 0 ? kNoEntry : graph_.entry_point());
  w.u32(static_cast<std::uint32_t>(graph_.max_level()));  // -1 becomes FFFFFFFF; read back as int32
  for (NodeId node = 0; node < n; ++node) {
    w.u64(ids_[node]);
    w.u32(static_cast<std::uint32_t>(graph_.level(node)));
  }
  for (NodeId node = 0; node < n; ++node) {
    for (int layer = 0; layer <= graph_.level(node); ++layer) {
      const auto links = graph_.links(node, layer);
      w.u32(static_cast<std::uint32_t>(links.size()));
      for (const NodeId other : links) w.u32(other);
    }
  }
  for (const float x : data_) w.f32(x);
  std::vector<unsigned char>& bytes = w.data();
  w.u64(fnv1a(bytes.data(), bytes.size()));
  if (bytes.size() != expected) throw std::logic_error("index file size formula is out of date");
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!out) throw std::runtime_error("could not write the index");
}

void HnswIndex::save(const std::filesystem::path& path) const {
  require_floats("save");  // before creating the temporary file, so a refused save leaves nothing behind
  require_no_deletions();
  // Write a temporary file next to the target, then rename it over the target. Rename within one directory is
  // atomic, so the target is always either the old complete file or the new complete file.
  std::filesystem::path tmp = path;
  tmp += ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create " + tmp.string());
    try {
      save(out);
      out.close();  // flushes: a full disk shows up here
      if (!out) throw std::runtime_error("could not write " + tmp.string());
    } catch (...) {
      out.close();
      std::error_code ignored;
      std::filesystem::remove(tmp, ignored);
      throw;
    }
  }
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    throw std::runtime_error("cannot replace " + path.string() + ": " + ec.message());
  }
}

HnswIndex HnswIndex::load(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  return load(in);
}

HnswIndex HnswIndex::load(std::istream& in) {
  const std::vector<unsigned char> bytes = read_all(in);
  Reader r(bytes.data(), bytes.size());

  // 1. Is it our file at all? Checked before anything else, so a foreign file gets the plainest message.
  r.need(sizeof kMagic, "the magic number");
  if (std::memcmp(r.here(), kMagic, sizeof kMagic) != 0) {
    throw FormatError("not a vsearch HNSW index (wrong magic number)");
  }
  r.skip(sizeof kMagic);
  // 2. Can this build read this version?
  r.need(4, "the format version");
  const std::uint32_t version = r.u32();
  if (version != kFormatVersion) {
    throw FormatError("format version " + std::to_string(version) + " is not supported (this build reads " +
                      std::to_string(kFormatVersion) + ")");
  }
  // 3. The rest of the header, then each value checked.
  r.need(kHeaderBytes - 12, "the header");
  const std::uint32_t metric_code = r.u32();
  const std::uint64_t dim = r.u64();
  HnswParams p;
  p.m = r.u64();
  p.max_degree = r.u64();
  p.max_degree0 = r.u64();
  p.ef_construction = r.u64();
  p.seed = r.u64();
  const std::uint32_t selection = r.u32();
  const std::uint32_t keep_pruned = r.u32();
  const std::uint64_t draws = r.u64();
  const std::uint64_t n = r.u64();
  const std::uint32_t entry = r.u32();
  const auto max_level = static_cast<std::int32_t>(r.u32());

  if (metric_code > 2) throw FormatError("unknown metric code " + std::to_string(metric_code));
  if (selection > 1) throw FormatError("unknown selection code " + std::to_string(selection));
  if (keep_pruned > 1) throw FormatError("keep_pruned must be 0 or 1, not " + std::to_string(keep_pruned));
  if (p.max_degree == 0 || p.max_degree0 == 0) throw FormatError("degree caps of 0 in the header");
  if (p.max_degree > 4096 || p.max_degree0 > 4096) throw FormatError("degree caps above 4096 in the header");
  p.selection = selection == 1 ? Selection::kSimple : Selection::kHeuristic;
  p.keep_pruned = keep_pruned == 1;
  if (n >= LayeredGraph::kNoNode) throw FormatError("node count " + std::to_string(n) + " is too large");
  if (draws > n) {  // each add draws one level, add_with_level none: more draws than nodes is impossible
    throw FormatError(std::to_string(draws) + " level draws for " + std::to_string(n) + " nodes");
  }
  // 4. Sizes against the file, before allocating. Each node needs at least its id and level (12), its layer-0
  // link count (4) and its vector (4 dim), and the checksum follows. Divisions, not multiplications: no overflow.
  const std::size_t body = r.left();
  if (n > 0 && (dim > body / 4 || n > body / (16 + 4 * dim))) {
    throw FormatError("header says " + std::to_string(n) + " vectors of dimension " + std::to_string(dim) +
                      ", more than the " + std::to_string(bytes.size()) + "-byte file can hold");
  }

  HnswIndex index = [&] {
    try {
      return HnswIndex(static_cast<std::size_t>(dim), static_cast<Metric>(metric_code), p);
    } catch (const std::invalid_argument& e) {  // the constructor's own checks (dim 0, m < 2, ...)
      throw FormatError(std::string("invalid header: ") + e.what());
    }
  }();

  // 5. Ids and levels. The total number of lists is checked against the file before the graph allocates them.
  r.need(static_cast<std::size_t>(n) * 12, "the ids and levels");
  std::vector<std::uint32_t> levels(static_cast<std::size_t>(n));
  index.ids_.resize(static_cast<std::size_t>(n));
  index.deleted_.assign(static_cast<std::size_t>(n), 0);  // format v1: nothing deleted
  std::size_t lists = 0;
  for (std::size_t node = 0; node < n; ++node) {
    index.ids_[node] = r.u64();
    levels[node] = r.u32();
    if (levels[node] > kMaxLevel) {
      throw FormatError("node " + std::to_string(node) + " has level " + std::to_string(levels[node]) +
                        " (most possible is " + std::to_string(kMaxLevel) + ")");
    }
    lists += levels[node] + 1;
  }
  if (lists > r.left() / 4) throw FormatError(std::to_string(lists) + " link lists can't fit in the rest of the file");

  index.graph_.reserve(static_cast<std::size_t>(n));
  for (std::size_t node = 0; node < n; ++node) index.graph_.add_node(static_cast<int>(levels[node]));
  // The graph chose its own entry point (the first tallest node, as insert does). The header must agree.
  const std::uint32_t expected_entry = n == 0 ? kNoEntry : index.graph_.entry_point();
  if (entry != expected_entry || max_level != index.graph_.max_level()) {
    throw FormatError("header says entry point " + std::to_string(entry) + " at level " + std::to_string(max_level) +
                      ", but the levels give " + std::to_string(expected_entry) + " at level " +
                      std::to_string(index.graph_.max_level()));
  }
  // Duplicate ids aren't rejected here: the id map simply ends up with fewer entries, and check() (rule 8) reports
  // it below. One place judges consistency, and it is the same place the tests exercise.
  index.node_of_.reserve(static_cast<std::size_t>(n));
  for (std::size_t node = 0; node < n; ++node) index.node_of_.emplace(index.ids_[node], static_cast<NodeId>(node));

  // 6. Link lists. Counts are checked against the layer's cap; the node numbers in them are judged by check().
  std::vector<NodeId> links;
  for (std::size_t node = 0; node < n; ++node) {
    const auto nd = static_cast<NodeId>(node);
    for (int layer = 0; layer <= static_cast<int>(levels[node]); ++layer) {
      auto where = [&] { return "links of node " + std::to_string(node) + " on layer " + std::to_string(layer); };
      r.need(4, where);
      const std::uint32_t count = r.u32();
      if (count > index.graph_.degree_cap(layer)) {
        throw FormatError(where() + ": " + std::to_string(count) + " links, cap is " +
                          std::to_string(index.graph_.degree_cap(layer)));
      }
      r.need(static_cast<std::size_t>(count) * 4, where);
      links.resize(count);
      for (NodeId& other : links) other = r.u32();
      index.graph_.set_links(nd, layer, links);
    }
  }

  // 7. Vectors: finite, and of length 1 for cosine (search assumes it and never re-normalises stored vectors).
  const std::size_t floats = static_cast<std::size_t>(n) * static_cast<std::size_t>(dim);
  r.need(floats * 4, "the vectors");
  index.data_.resize(floats);
  for (float& x : index.data_) x = r.f32();
  for (std::size_t node = 0; node < n; ++node) {
    double length2 = 0;
    for (std::size_t i = 0; i < dim; ++i) {
      const float x = index.data_[node * dim + i];
      if (!std::isfinite(x)) throw FormatError("vector of node " + std::to_string(node) + " has a non-finite value");
      length2 += static_cast<double>(x) * x;
    }
    if (index.metric_ == Metric::kCosine && std::abs(length2 - 1.0) > 1e-3) {
      throw FormatError("cosine vector of node " + std::to_string(node) + " is not normalised");
    }
  }

  // 8. Checksum over everything before it, then nothing may follow it.
  r.need(kChecksumBytes, "the checksum");
  const std::uint64_t computed = fnv1a(bytes.data(), r.pos());
  const std::uint64_t stored = r.u64();
  if (stored != computed) throw FormatError("checksum mismatch: the file is damaged");
  if (r.left() != 0) throw FormatError("file has " + std::to_string(r.left()) + " unexpected bytes after the end");

  // 9. The same invariant checker every test uses, all 8 rules (ADR 0012).
  const GraphReport report = index.check();
  if (!report.ok()) throw FormatError("graph fails the invariant check: " + report.summary());

  index.levels_.skip(draws);  // later adds continue the same random level stream
  return index;
}

}  // namespace vsearch
