#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "vsearch/graph_check.hpp"
#include "vsearch/graph_search.hpp"
#include "vsearch/layered_graph.hpp"
#include "vsearch/level_generator.hpp"
#include "vsearch/scalar_quantizer.hpp"
#include "vsearch/types.hpp"

namespace vsearch {

// Optional counters filled in by HnswIndex::search: work done, independent of machine speed.
struct SearchStats {
  std::size_t distance_computations = 0;
};

enum class Selection {
  kHeuristic,  // paper Algorithm 4: diverse links, keeps links between clusters (default, as in the paper/hnswlib)
  kSimple,     // paper Algorithm 3: the m closest (for comparison and worked examples)
};

// Thrown by HnswIndex::load when the bytes are not a valid index file: wrong magic, unknown version, a file that
// ends early, a checksum mismatch, or a graph that breaks an invariant. Never a half-loaded index.
class FormatError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct HnswParams {
  std::size_t m = 16;                           // links a new node makes on each of its layers
  std::size_t max_degree = 0;                   // cap on upper layers; 0 means m
  std::size_t max_degree0 = 0;                  // cap on layer 0; 0 means 2 * m
  std::size_t ef_construction = 200;            // beam width while inserting
  std::uint64_t seed = 42;                      // for the random levels: same seed, same graph
  Selection selection = Selection::kHeuristic;  // used for a new node's links and for trimming
  bool keep_pruned = false;                     // heuristic only: fill up to the limit with skipped candidates
};

// Hierarchical navigable small world index (Malkov & Yashunin, arXiv 1603.09320).
// Insert (Algorithm 1): from the entry point, greedy search (ef = 1) down through the layers above the new
// node's level, then on each of its layers search with ef = efConstruction, link to the m closest both ways,
// trim over-full lists to that layer's cap, and use all results as entry points for the layer below.
class HnswIndex {
 public:
  // Throws std::invalid_argument if dim is 0, m < 2, a cap < m, or ef_construction is 0.
  HnswIndex(std::size_t dim, Metric metric, HnswParams params = {});

  // Room for `n` vectors in total, so adding up to n doesn't reallocate (growth by doubling left up to ~2x
  // the vector memory unused). Optional, like std::vector::reserve.
  void reserve(std::size_t n);

  // Same input rules as the other indexes: right length, finite values, new id.
  void add(VectorId id, std::span<const float> vector);

  // As add, with the level chosen by the caller instead of at random. For tests and worked examples.
  void add_with_level(VectorId id, std::span<const float> vector, int level);

  // Adds a batch: ids[i] gets row i of `vectors` (ids.size() * dim() floats), linked on `threads` threads (0: one
  // per hardware thread). Every vector and id is checked before anything changes (add's rules, plus no id twice
  // in the batch). With one thread the index is identical to calling add() for each row in order; with more,
  // links depend on timing (same levels; invariants hold; recall within noise). No search or other add may run
  // at the same time. ADR 0025.
  void add_many(std::span<const VectorId> ids, std::span<const float> vectors, std::size_t threads);

  // Algorithm 5: greedy (ef = 1) from the entry point down to layer 1, then a beam search of width
  // max(ef, k) on layer 0. Returns the (approximately) k closest, closest first; equal distances in insertion
  // order; user ids. If stats is given, it receives the number of distance computations.
  std::vector<SearchResult> search(std::span<const float> query, std::size_t k, std::size_t ef,
                                   SearchStats* stats = nullptr) const;

  // Searches many queries at once on `threads` threads (0: one per hardware thread). `queries` holds n * dim()
  // floats, row after row; result i belongs to query i and equals search(query i, k, ef). Safe because search only
  // reads the index and each thread has its own visited table; no add() may run at the same time (ADR 0024).
  // Throws std::invalid_argument if queries.size() isn't a multiple of dim(); a query that search() would reject
  // stops the batch and its exception is rethrown here. If stats is given, it receives the total distance count.
  std::vector<std::vector<SearchResult>> search_many(std::span<const float> queries, std::size_t k, std::size_t ef,
                                                     std::size_t threads, SearchStats* stats = nullptr) const;

  // Software prefetching in search (ADR 0028): before computing the distances of an expanded node's new
  // neighbours, request the first `lines` 64-byte cache lines of each one's vector (0: off; never past the vector).
  // Default 8: a whole 128-dimension vector, fastest on SIFT-1M (1.4x vs off). A hint only: results are identical for
  // every value. Not saved with the index; not safe to change while searches run.
  void set_prefetch_lines(std::size_t lines) { prefetch_lines_ = lines; }
  std::size_t prefetch_lines() const { return prefetch_lines_; }

  // int8 scalar quantization (ADR 0030, 0031). quantize() trains a ScalarQuantizer on the stored vectors and keeps
  // a one-byte code per value; vectors added later are encoded with the same quantizer (values outside its range
  // are clamped and counted in quantization_clamped()). From then on search walks the graph with code distances
  // (asymmetric: the query stays float32) and re-ranks the best `rerank` of its beam with the float32 vectors,
  // which stay in memory; rerank 0 returns the code distances as they are (for cosine, halved: 1 - cos). The graph
  // itself is unchanged. L2 and cosine only (cosine vectors are unit length, so L2 ranks them the same); throws
  // std::invalid_argument for inner product, std::logic_error if the index is empty. Calling it again retrains.
  // Not saved with the index: re-run after load(). Not safe while searches or adds run.
  void quantize();
  bool quantized() const { return quantizer_.has_value(); }
  const ScalarQuantizer& quantizer() const { return quantizer_.value(); }  // throws std::bad_optional_access
  std::size_t quantization_clamped() const { return clamped_; }
  // Used only when quantized; default 0. Throws std::logic_error for a nonzero value once the floats are dropped.
  void set_rerank(std::size_t candidates);
  std::size_t rerank() const { return rerank_; }

  // Codes only (ADR 0032): frees the float32 vectors, so the index keeps 1 byte per value instead of 4 (+1).
  // The index becomes search-only: re-ranking needs the floats, adding needs them to choose links, and the file
  // format stores them, so set_rerank (nonzero), add, add_with_level, add_many and save then throw std::logic_error.
  // Requires quantize() first (std::logic_error otherwise). Sets rerank to 0. Cannot be undone.
  void drop_float_vectors();
  bool has_float_vectors() const { return !floats_dropped_; }

  // Tombstone delete (ADR 0033): the vector is never returned again, but its node stays in the graph as a road for
  // other searches (removing it could cut nodes off). Its id becomes free: adding it again makes a new node. Memory
  // isn't reclaimed (rebuild to compact). Returns false if the id isn't in the index. Like add, not while searches
  // or adds run. While any vector is deleted, save() throws std::logic_error (format v1 has no deletion marks).
  bool remove(VectorId id);
  std::size_t deleted_count() const { return deleted_count_; }

  std::size_t dim() const { return dim_; }
  Metric metric() const { return metric_; }
  std::size_t size() const { return ids_.size() - deleted_count_; }  // live vectors (deleted ones not counted)
  std::size_t node_count() const { return ids_.size(); }             // graph nodes, tombstones included
  bool contains(VectorId id) const { return node_of_.contains(id); }
  const HnswParams& params() const { return params_; }
  const LayeredGraph& graph() const { return graph_; }  // for tests and invariant checks
  VectorId id_of(NodeId node) const { return ids_[node]; }

  // Graph invariants (check_graph) plus the index's own: one id per node, the id map agrees, vector storage holds
  // exactly size() * dim floats. Empty violations = all hold. For tests and after loading (ADR 0012).
  GraphReport check() const;

  // Binary save / load (ADR 0016). Format version 1, every number little-endian, fixed width:
  //   offset 0   magic   89 56 53 48 0D 0A 1A 0A  ("\x89VSH\r\n\x1a\n": breaks visibly under text-mode or 7-bit copies)
  //          8   u32 version (1)     12 u32 metric      16 u64 dim         24 u64 m
  //         32   u64 max_degree      40 u64 max_degree0 48 u64 ef_construction        56 u64 seed
  //         64   u32 selection       68 u32 keep_pruned 72 u64 level draws 80 u64 count n
  //         88   u32 entry point (FFFFFFFF if empty)    92 i32 max level (-1 if empty)
  //         96   n x (u64 id, u32 level)
  //              per node, per layer 0..level: u32 link count, then that many u32 node numbers
  //              n x dim x float32 (IEEE bits), the stored vectors (normalised already for cosine)
  //     end - 8  u64 FNV-1a checksum of every byte before it
  // save(path) writes path + ".tmp" and renames it over path, so a crash mid-save leaves the old file intact.
  // Throws std::runtime_error if the file can't be written.
  void save(const std::filesystem::path& path) const;
  void save(std::ostream& out) const;
  // Reads a file written by save. Checks every field, the sizes against the file length before allocating, the
  // checksum, and then all 8 invariant rules (check()). Throws FormatError on any problem, std::runtime_error if
  // the file can't be opened. The loaded index answers every query exactly as the saved one did, and further adds
  // continue the same random level stream.
  static HnswIndex load(const std::filesystem::path& path);
  static HnswIndex load(std::istream& in);
  static constexpr std::uint32_t kFormatVersion = 1;

  // Bytes held, by part. The id map is an estimate (one hash node per id plus the bucket array).
  struct Memory {
    std::size_t vector_bytes = 0;
    std::size_t code_bytes = 0;  // int8 codes and the quantizer, if quantized
    std::size_t id_bytes = 0;
    LayeredGraph::Memory graph;
    std::size_t total() const { return vector_bytes + code_bytes + id_bytes + graph.total(); }
  };
  Memory memory() const {
    Memory m;
    m.vector_bytes = data_.capacity() * sizeof(float);
    m.code_bytes = codes_.capacity() + (quantizer_ ? 2 * dim_ * sizeof(float) : 0);
    m.id_bytes = ids_.capacity() * sizeof(VectorId) + deleted_.capacity() + node_of_.bucket_count() * sizeof(void*) +
                 node_of_.size() * (sizeof(void*) + sizeof(std::pair<const VectorId, NodeId>));
    m.graph = graph_.memory();
    return m;
  }

 private:
  std::span<const float> vector_of(NodeId node) const { return {data_.data() + node * dim_, dim_}; }
  std::span<const std::uint8_t> code_of(NodeId node) const { return {codes_.data() + node * dim_, dim_}; }
  void encode_last();  // after a vector is appended to data_: appends its code, if quantized
  void insert(VectorId id, std::span<const float> vector, int level);
  std::vector<SearchResult> search_quantized(std::span<const float> query, std::size_t k, std::size_t ef,
                                             VisitedTable& visited, SearchStats* stats) const;
  // A function giving a node's links on one layer, for search_layer.
  auto layer_links(int layer) const {
    return [this, layer](NodeId n) { return graph_.links(n, layer); };
  }
  // Greedy walk (ef = 1) from `from`, on each layer from `top` down to `stop` + 1. Returns where it ends:
  // the starting point for layer `stop`. Used by both insert (phase 1) and search.
  template <typename DistanceFn>
  NodeId greedy_descent(NodeId from, int top, int stop, DistanceFn&& distance, VisitedTable& visited) const {
    for (int layer = top; layer > stop; --layer) {
      const NodeId start[] = {from};
      from = static_cast<NodeId>(search_layer(start, 1, layer_links(layer), distance, visited).front().id);
    }
    return from;
  }
  // The layer-0 beam of a query: with or without prefetching, and with the deletion filter only if anything is
  // deleted (so an index without deletes runs exactly the unfiltered search).
  template <typename DistanceFn, typename PrefetchFn>
  std::vector<SearchResult> layer0(std::span<const NodeId> start, std::size_t ef, DistanceFn& distance,
                                   VisitedTable& visited, bool no_prefetch, PrefetchFn& prefetch) const {
    if (deleted_count_ == 0) {
      return no_prefetch ? search_layer(start, ef, layer_links(0), distance, visited)
                         : search_layer(start, ef, layer_links(0), distance, visited, prefetch);
    }
    auto live = [this](NodeId n) { return deleted_[n] == 0; };
    return no_prefetch ? search_layer(start, ef, layer_links(0), distance, visited, NoPrefetch{}, live)
                       : search_layer(start, ef, layer_links(0), distance, visited, prefetch, live);
  }
  struct BuildLocks;  // add_many's locks: one for the entry point, striped ones for link lists (hnsw_index.cpp)
  // Links an already-added node into the graph while other threads do the same (add_many).
  void link_concurrently(NodeId node, BuildLocks& locks);
  void shrink(NodeId node, int layer);  // cut node's list on the layer back to its cap, with the selection rule
  // Chooses up to `limit` of `candidates` (distances measured from `node`) by params_.selection.
  std::vector<SearchResult> select(std::span<const SearchResult> candidates, std::size_t limit) const;

  std::size_t dim_;
  Metric metric_;
  HnswParams params_;
  LevelGenerator levels_;
  LayeredGraph graph_;
  std::vector<float> data_;            // row-major, one row per node
  std::vector<VectorId> ids_;          // node -> user id (a deleted node keeps its old id)
  std::vector<std::uint8_t> deleted_;  // node -> 1 if removed (a tombstone)
  std::size_t deleted_count_ = 0;
  std::unordered_map<VectorId, NodeId> node_of_;
  VisitedTable visited_;                      // scratch for insertion searches
  mutable VisitedPool search_visited_;        // scratch for searches, one table per concurrent search (ADR 0024)
  std::size_t prefetch_lines_ = 8;            // see set_prefetch_lines
  std::optional<ScalarQuantizer> quantizer_;  // set by quantize()
  std::vector<std::uint8_t> codes_;           // row-major, one code per node, if quantized
  std::size_t clamped_ = 0;                   // values clamped while encoding
  std::size_t rerank_ = 0;                    // see set_rerank
  bool floats_dropped_ = false;               // see drop_float_vectors
  void require_floats(const char* what) const;
  void require_no_deletions() const;  // save: format v1 has no deletion marks (ADR 0033)
};

}  // namespace vsearch
