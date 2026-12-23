// vsearch_bench: load a dataset in fvecs/ivecs form, build an index, time the queries, report recall.
//
//   vsearch_bench [--data PREFIX] [--k K] [--repeats N] [--save-truth FILE]
//                 [--index brute|nsw|hnsw] [--m M1,M2,...] [--efc EFC1,EFC2,...] [--ef EF1,EF2,...]
//                 [--selection heuristic|simple] [--keep-pruned] [--save-index FILE | --load-index FILE]
//                 [--kernel scalar|avx2] [--queries N] [--threads N] [--build-threads N] [--prefetch LINES]
//                 [--quantize] [--rerank R] [--drop-floats]
//
// PREFIX names the files PREFIX_base.fvecs, PREFIX_query.fvecs, PREFIX_groundtruth.ivecs
// (default data/siftsmall/siftsmall). Single thread. Times only the searches: one warm-up pass,
// then N timed passes over all queries; reports the median pass. For nsw/hnsw, one row per efSearch value;
// hnsw also reports distance computations per query (exact, unlike time), memory, and, for each (M, efC)
// pair in the sweep, the fastest efSearch reaching recall@k >= 0.95.
// --save-index writes the built HNSW index to FILE (timed); --load-index reads one instead of building (timed,
// and its M / efConstruction come from the file). Both take a single (M, efC) pair.
// --prefetch LINES: HNSW search prefetches that many cache lines of each new neighbour's vector (0: off; ADR 0028).
// --quantize: after building or loading, HNSW search walks the graph on int8 codes (ADR 0030, 0031); --rerank R
// re-measures the best R of the beam with float32 (default 0: code distances only). Quantizing is timed.
// --drop-floats (with --quantize, no re-ranking): frees the float32 vectors, codes only (ADR 0032).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/distance.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/nsw_index.hpp"
#include "vsearch/recall.hpp"
#include "vsearch/vecs_io.hpp"

#if defined(_WIN32)
// clang-format off: windows.h must come before psapi.h
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
// clang-format on
#else
#include <sys/resource.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  std::string prefix = "data/siftsmall/siftsmall";
  std::size_t k = 10;
  int repeats = 5;
  std::string save_truth;
  std::string index = "brute";
  std::vector<std::size_t> ms{16};
  std::vector<std::size_t> efcs{200};
  std::vector<std::size_t> efs{10, 20, 40, 80, 160};
  std::string selection = "heuristic";
  bool keep_pruned = false;
  std::string save_index;
  std::string load_index;
  std::string kernel;             // empty: the start-up choice (best, or VSEARCH_KERNEL)
  std::size_t queries = 0;        // 0: all; else the first N queries (and their ground-truth rows)
  std::size_t threads = 1;        // HNSW only: timed passes use search_many on this many threads (ADR 0024)
  std::size_t build_threads = 0;  // HNSW only: 0 builds with add() in order; N builds with add_many on N threads
  long prefetch = -1;             // HNSW only: -1 keeps the index's default; else set_prefetch_lines (ADR 0028)
  bool quantize = false;          // HNSW only: search on int8 codes (ADR 0031)
  long rerank = -1;               // HNSW only, with --quantize: candidates re-ranked with float32 (-1: the default, 0)
  bool drop_floats = false;       // HNSW only, with --quantize: free the float32 vectors (ADR 0032)
};

std::vector<std::size_t> parse_list(const std::string& text) {
  std::vector<std::size_t> out;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t comma = text.find(',', start);
    out.push_back(std::stoul(text.substr(start, comma - start)));
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return out;
}

[[noreturn]] void usage(const char* why) {
  std::fprintf(stderr,
               "error: %s\nusage: vsearch_bench [--data PREFIX] [--k K] [--repeats N] "
               "[--save-truth FILE] [--index brute|nsw|hnsw] [--m A,B,...] [--efc A,B,...] [--ef A,B,...] "
               "[--selection heuristic|simple] [--keep-pruned] [--save-index FILE | --load-index FILE] [--kernel "
               "scalar|avx2] [--queries N] [--threads N] [--build-threads N] [--prefetch LINES] [--quantize] "
               "[--rerank R] [--drop-floats]\n",
               why);
  std::exit(2);
}

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) usage(("missing value after " + a).c_str());
      return argv[++i];
    };
    // clang-format off: one option per line, read as a table
    if (a == "--data") o.prefix = value();
    else if (a == "--k") o.k = std::stoul(value());
    else if (a == "--repeats") o.repeats = std::stoi(value());
    else if (a == "--save-truth") o.save_truth = value();
    else if (a == "--index") o.index = value();
    else if (a == "--m") o.ms = parse_list(value());
    else if (a == "--efc") o.efcs = parse_list(value());
    else if (a == "--ef") o.efs = parse_list(value());
    else if (a == "--selection") o.selection = value();
    else if (a == "--keep-pruned") o.keep_pruned = true;
    else if (a == "--save-index") o.save_index = value();
    else if (a == "--load-index") o.load_index = value();
    else if (a == "--kernel") o.kernel = value();
    else if (a == "--queries") o.queries = std::stoul(value());
    else if (a == "--threads") o.threads = std::stoul(value());
    else if (a == "--build-threads") o.build_threads = std::stoul(value());
    else if (a == "--prefetch") o.prefetch = std::stol(value());
    else if (a == "--quantize") o.quantize = true;
    else if (a == "--rerank") o.rerank = std::stol(value());
    else if (a == "--drop-floats") o.drop_floats = true;
    else usage(("unknown argument " + a).c_str());
    // clang-format on
  }
  if (o.k == 0 || o.repeats < 1) usage("k and repeats must be at least 1");
  if (o.threads == 0) usage("--threads must be at least 1");
  if (o.threads > 1 && o.index != "hnsw") usage("--threads needs --index hnsw");
  if (o.build_threads > 0 && o.index != "hnsw") usage("--build-threads needs --index hnsw");
  if (o.prefetch != -1 && (o.index != "hnsw" || o.prefetch < 0)) usage("--prefetch N needs --index hnsw and N >= 0");
  if (o.quantize && o.index != "hnsw") usage("--quantize needs --index hnsw");
  if (o.rerank != -1 && (!o.quantize || o.rerank < 0)) usage("--rerank R needs --quantize and R >= 0");
  if (o.drop_floats && (!o.quantize || o.rerank > 0)) usage("--drop-floats needs --quantize and no re-ranking");
  if (o.drop_floats && !o.save_index.empty()) usage("--drop-floats can't be saved (the format stores the floats)");
  if (o.build_threads > 0 && !o.load_index.empty()) usage("--build-threads builds: not with --load-index");
  if (o.selection != "heuristic" && o.selection != "simple") usage("--selection must be heuristic or simple");
  if (!o.kernel.empty() && o.kernel != "scalar" && o.kernel != "avx2") usage("--kernel must be scalar or avx2");
  if (o.index == "nsw" && (o.ms.size() != 1 || o.efcs.size() != 1)) usage("nsw takes one --m and one --efc");
  if (o.index != "brute" && o.index != "nsw" && o.index != "hnsw") usage("--index must be brute, nsw or hnsw");
  if (!o.save_index.empty() || !o.load_index.empty()) {
    if (o.index != "hnsw") usage("--save-index and --load-index need --index hnsw");
    if (!o.save_index.empty() && !o.load_index.empty()) usage("give --save-index or --load-index, not both");
    if (o.ms.size() != 1 || o.efcs.size() != 1) usage("--save-index / --load-index take one --m and one --efc");
  }
  return o;
}

// The most memory this process has held at once, from the OS: the peak working set on Windows, the maximum
// resident set on Linux. Unlike HnswIndex::memory() it includes the loaded dataset, allocator slack and buffers.
double peak_process_mib() {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return -1;
  return static_cast<double>(pmc.PeakWorkingSetSize) / (1 << 20);
#else
  rusage u{};
  if (getrusage(RUSAGE_SELF, &u) != 0) return -1;
  return static_cast<double>(u.ru_maxrss) / 1024;  // KiB on Linux
#endif
}

// What built this binary, printed with every run so a saved output says how its numbers were made (ADR 0017).
// Returns false for builds whose timings mean nothing (asserts on, unoptimised, or sanitizers).
bool print_environment(std::size_t threads) {
#if defined(__clang__)
  const std::string compiler = std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
  const std::string compiler = std::string("GCC ") + __VERSION__;
#elif defined(_MSC_VER)
  const std::string compiler = "MSVC " + std::to_string(_MSC_VER);
#else
  const std::string compiler = "unknown compiler";
#endif
  bool timing_ok = true;
  std::string build;
#ifdef NDEBUG
  build = "NDEBUG";
#else
  build = "asserts ON";
  timing_ok = false;
#endif
#if defined(__GNUC__) && !defined(__OPTIMIZE__)
  build += ", NOT optimised";
  timing_ok = false;
#elif defined(__OPTIMIZE__)
  build += ", optimised";
#endif
#if defined(__SANITIZE_ADDRESS__)
  build += ", ASan ON";
  timing_ok = false;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
  build += ", ASan ON";
  timing_ok = false;
#endif
#endif
  std::printf(
      "env       %s; %s; %zu-bit; %u logical CPUs usable by this process; searches run on %zu thread%s; "
      "distance kernel %s (best here: %s)\n",
      compiler.c_str(), build.c_str(), sizeof(void*) * 8, std::thread::hardware_concurrency(), threads,
      threads == 1 ? "" : "s", vsearch::kernel_name(vsearch::active_kernel()),
      vsearch::kernel_name(vsearch::best_kernel()));
  if (!timing_ok) std::fprintf(stderr, "WARNING: not a Release build: timings below are not representative\n");
  return timing_ok;
}

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

}  // namespace

int main(int argc, char** argv) try {
  const Options opt = parse(argc, argv);
  if (!opt.kernel.empty()) {  // throws if this CPU can't run it
    vsearch::set_kernel(opt.kernel == "avx2" ? vsearch::Kernel::kAvx2 : vsearch::Kernel::kScalar);
  }
  print_environment(opt.threads);
  const auto base = vsearch::read_fvecs(opt.prefix + "_base.fvecs");
  // --queries N keeps the first N queries and their ground-truth rows: for runs that would be too long with all of
  // them (brute force on SIFT-1M: ~210 s per pass). QPS is a per-query rate, so a sample estimates it.
  const auto first = [&](auto m) {
    if (opt.queries == 0) return m;
    if (opt.queries > m.rows) usage("--queries is larger than the number of queries");
    m.rows = opt.queries;
    m.values.resize(m.rows * m.dim);
    return m;
  };
  const auto queries = first(vsearch::read_fvecs(opt.prefix + "_query.fvecs"));
  const auto truth = first(vsearch::read_ivecs(opt.prefix + "_groundtruth.ivecs"));
  if (base.dim != queries.dim) usage("base and query dimensions differ");
  if (opt.k > truth.dim) usage("k is larger than the ground truth's row length");

  std::printf("dataset   %s: %zu base x %zu dims, %zu queries, truth top-%zu\n", opt.prefix.c_str(), base.rows,
              base.dim, queries.rows, truth.dim);

  // Times `search(query_row)` over all queries: one warm-up pass, then opt.repeats timed passes.
  struct Timed {
    std::vector<std::vector<vsearch::SearchResult>> results;
    double median, min, max;
  };
  auto time_passes = [&](auto&& search) {
    auto pass = [&] {
      std::vector<std::vector<vsearch::SearchResult>> results(queries.rows);
      for (std::size_t q = 0; q < queries.rows; ++q) results[q] = search(queries.row(q));
      return results;
    };
    pass();  // warm-up: caches, page faults
    Timed t{};
    std::vector<double> secs;
    for (int r = 0; r < opt.repeats; ++r) {
      const auto start = Clock::now();
      t.results = pass();
      secs.push_back(seconds_since(start));
    }
    std::sort(secs.begin(), secs.end());
    t.median = secs[secs.size() / 2];
    t.min = secs.front();
    t.max = secs.back();
    return t;
  };
  // As time_passes, for a whole batch at once (search_many on several threads): one warm-up, then timed batches.
  auto time_batches = [&](auto&& batch) {
    batch();
    Timed t{};
    std::vector<double> secs;
    for (int r = 0; r < opt.repeats; ++r) {
      const auto start = Clock::now();
      t.results = batch();
      secs.push_back(seconds_since(start));
    }
    std::sort(secs.begin(), secs.end());
    t.median = secs[secs.size() / 2];
    t.min = secs.front();
    t.max = secs.back();
    return t;
  };
  // Per-query latency: one pass with every query timed on its own (after the passes above warmed the caches).
  struct Latency {
    double p50, p99, max;
  };
  auto query_latencies = [&](auto&& search) {
    std::vector<double> us(queries.rows);
    for (std::size_t q = 0; q < queries.rows; ++q) {
      const auto start = Clock::now();
      const auto r = search(queries.row(q));
      us[q] = 1e6 * seconds_since(start);
      if (r.empty()) us[q] = -1;  // keeps the result alive; never true here (k >= 1, index not empty)
    }
    std::sort(us.begin(), us.end());
    auto at = [&](double p) {
      return us[std::min(us.size() - 1, static_cast<std::size_t>(p * static_cast<double>(us.size())))];
    };
    return Latency{at(0.50), at(0.99), us.back()};
  };
  const double nq = static_cast<double>(queries.rows);
  std::vector<std::vector<vsearch::SearchResult>> deep;  // top-(truth depth), for --save-truth

  if (opt.index == "brute") {
    auto start = Clock::now();
    vsearch::BruteForceIndex index(base.dim, vsearch::Metric::kL2);
    for (std::size_t i = 0; i < base.rows; ++i) index.add(i, base.row(i));
    std::printf("index     brute force, build %.3f s\n", seconds_since(start));

    const Timed t = time_passes([&](std::span<const float> q) { return index.search(q, opt.k); });
    const double qps = nq / t.median;
    std::printf("search    k=%zu, %d timed passes, median %.4f s/pass (min %.4f, max %.4f)\n", opt.k, opt.repeats,
                t.median, t.min, t.max);
    std::printf("speed     %.0f QPS, %.1f us/query (single thread)\n", qps, 1e6 / qps);
    std::printf("recall@%zu %.4f\n", opt.k, vsearch::mean_recall_at_k(t.results, truth, opt.k));

    deep.resize(queries.rows);
    for (std::size_t q = 0; q < queries.rows; ++q) deep[q] = index.search(queries.row(q), truth.dim);
    std::printf("recall    @1 %.4f   @10 %.4f   @%zu %.4f\n", vsearch::mean_recall_at_k(deep, truth, 1),
                vsearch::mean_recall_at_k(deep, truth, std::min<std::size_t>(10, truth.dim)), truth.dim,
                vsearch::mean_recall_at_k(deep, truth, truth.dim));
  } else if (opt.index == "hnsw") {
    struct Best {
      std::size_t m, efc;
      double build_s, mib, bytes_per_node;
      std::size_t ef;  // 0: no efSearch in the sweep reached the target
      double recall, qps, dist;
    };
    std::vector<Best> summary;
    for (const std::size_t m : opt.ms) {
      for (const std::size_t efc : opt.efcs) {
        auto start = Clock::now();
        const bool loading = !opt.load_index.empty();
        vsearch::HnswIndex index = [&] {
          if (loading) return vsearch::HnswIndex::load(opt.load_index);  // checked: all 8 rules, before returning
          vsearch::HnswIndex built(
              base.dim, vsearch::Metric::kL2,
              vsearch::HnswParams{
                  .m = m,
                  .ef_construction = efc,
                  .selection = opt.selection == "simple" ? vsearch::Selection::kSimple : vsearch::Selection::kHeuristic,
                  .keep_pruned = opt.keep_pruned});
          if (opt.build_threads == 0) {
            built.reserve(base.rows);
            for (std::size_t i = 0; i < base.rows; ++i) built.add(i, base.row(i));
          } else {  // one batch, linked on N threads (ADR 0025)
            std::vector<vsearch::VectorId> ids(base.rows);
            for (std::size_t i = 0; i < base.rows; ++i) ids[i] = i;
            built.add_many(ids, std::span<const float>(base.values).first(base.rows * base.dim), opt.build_threads);
          }
          return built;
        }();
        const double build_s = seconds_since(start);
        if (opt.prefetch >= 0) index.set_prefetch_lines(static_cast<std::size_t>(opt.prefetch));
        if (loading) {
          if (index.size() != base.rows || index.dim() != base.dim) usage("the loaded index doesn't match the dataset");
          std::printf("\nloaded    %s (%.1f MiB) in %.3f s\n", opt.load_index.c_str(),
                      static_cast<double>(std::filesystem::file_size(opt.load_index)) / (1 << 20), build_s);
        }
        if (!opt.save_index.empty()) {
          const auto save_start = Clock::now();
          index.save(opt.save_index);
          std::printf("\nsaved     %s (%.1f MiB) in %.3f s\n", opt.save_index.c_str(),
                      static_cast<double>(std::filesystem::file_size(opt.save_index)) / (1 << 20),
                      seconds_since(save_start));
        }
        double quantize_s = 0;
        if (opt.quantize) {
          const auto quantize_start = Clock::now();
          index.quantize();
          quantize_s = seconds_since(quantize_start);
          if (opt.rerank >= 0) index.set_rerank(static_cast<std::size_t>(opt.rerank));
          if (opt.drop_floats) index.drop_float_vectors();
        }
        const auto& g = index.graph();
        const auto mem = index.memory();
        const double n = static_cast<double>(base.rows);
        const auto& prm = index.params();
        std::printf("\nindex     HNSW (%s%s), m=%zu caps %zu/%zu efConstruction=%zu seed=%llu, %s %.3f s%s, layers",
                    prm.selection == vsearch::Selection::kSimple ? "simple" : "heuristic",
                    prm.keep_pruned ? ", keep pruned" : "", prm.m, prm.max_degree, prm.max_degree0, prm.ef_construction,
                    static_cast<unsigned long long>(prm.seed), loading ? "load" : "build", build_s,
                    opt.build_threads == 0 ? ""
                                           : (" on " + std::to_string(opt.build_threads) +
                                              (opt.build_threads == 1 ? " thread" : " threads"))
                                                 .c_str());
        for (int l = 0; l <= g.max_level(); ++l) std::printf(" %zu", g.layer_size(l));
        std::printf(", prefetch %zu line%s", index.prefetch_lines(), index.prefetch_lines() == 1 ? "" : "s");
        if (index.quantized()) {
          std::printf(", int8 codes (quantize %.3f s, %zu values clamped), rerank %zu%s", quantize_s,
                      index.quantization_clamped(), index.rerank(),
                      index.has_float_vectors() ? "" : ", float32 vectors dropped");
        }
        // Every number below comes from a graph that passed the invariant checker (ADR 0012); a broken graph stops
        // here.
        const auto report = index.check();
        std::printf("\ncheck     %s; unreachable from the entry point, per layer:",
                    report.ok() ? "all 8 rules hold" : "FAILED");
        for (std::size_t l = 0; l < report.unreachable_per_layer.size(); ++l) {
          std::printf(" L%zu %zu", l, report.unreachable_per_layer[l]);
        }
        if (!report.ok()) {
          std::fprintf(stderr, "\n%s\n", report.summary().c_str());
          return 1;
        }
        std::printf(
            "\nmemory    %.2f MiB = %.0f B/node: vectors %.0f, links %.0f (%.1f links/node), bookkeeping %.0f, "
            "ids %.0f; %zu heap blocks for links\n",
            static_cast<double>(mem.total()) / (1 << 20), static_cast<double>(mem.total()) / n,
            static_cast<double>(mem.vector_bytes) / n, static_cast<double>(mem.graph.link_bytes) / n,
            static_cast<double>(mem.graph.links) / n, static_cast<double>(mem.graph.header_bytes) / n,
            static_cast<double>(mem.id_bytes) / n, mem.graph.allocations);
        if (index.quantized()) {
          std::printf("codes     %.2f MiB = %.0f B/node (int8; %s)\n", static_cast<double>(mem.code_bytes) / (1 << 20),
                      static_cast<double>(mem.code_bytes) / n,
                      index.has_float_vectors() ? "the float32 vectors above stay, for re-ranking"
                                                : "the float32 vectors are dropped");
        }
        std::printf("search    k=%zu, %d timed passes per row, median pass\n", opt.k, opt.repeats);
        std::printf("%8s %10s %10s %12s %14s\n", "efSearch", "recall@k", "QPS", "us/query", "dist/query");
        Best best{prm.m,
                  prm.ef_construction,
                  build_s,
                  static_cast<double>(mem.total()) / (1 << 20),
                  static_cast<double>(mem.total()) / n,
                  0,
                  0,
                  0,
                  0};
        std::vector<std::pair<std::size_t, Latency>> latencies;
        for (const std::size_t ef : opt.efs) {
          const Timed t =
              opt.threads == 1
                  ? time_passes([&](std::span<const float> q) { return index.search(q, opt.k, ef); })
                  : time_batches([&] {
                      return index.search_many(std::span<const float>(queries.values).first(queries.rows * queries.dim),
                                               opt.k, ef, opt.threads);
                    });
          std::size_t work = 0;
          for (std::size_t q = 0; q < queries.rows; ++q) {
            vsearch::SearchStats stats;
            index.search(queries.row(q), opt.k, ef, &stats);
            work += stats.distance_computations;
          }
          const double recall = vsearch::mean_recall_at_k(t.results, truth, opt.k);
          const double qps = nq / t.median, dist = static_cast<double>(work) / nq;
          std::printf("%8zu %10.4f %10.0f %12.1f %14.1f\n", ef, recall, qps, 1e6 * t.median / nq, dist);
          if (recall >= 0.95 && qps > best.qps)
            best = {prm.m, prm.ef_construction, build_s, best.mib, best.bytes_per_node, ef, recall, qps, dist};
          latencies.push_back(
              {ef, query_latencies([&](std::span<const float> q) { return index.search(q, opt.k, ef); })});
        }
        for (const auto& [ef, l] : latencies)
          std::printf("latency   ef %zu: p50 %.1f us, p99 %.1f us, max %.1f us (each query timed alone, one thread)\n",
                      ef, l.p50, l.p99, l.max);
        summary.push_back(best);
        if (&m == &opt.ms.back() && &efc == &opt.efcs.back()) {
          deep.resize(queries.rows);
          for (std::size_t q = 0; q < queries.rows; ++q) deep[q] = index.search(queries.row(q), truth.dim, truth.dim);
        }
      }
    }
    std::printf("\nsummary   fastest efSearch reaching recall@%zu >= 0.95, per (M, efConstruction)\n", opt.k);
    std::printf("%4s %6s %9s %8s %8s %6s %9s %8s %10s\n", "M", "efC", "build s", "MiB", "B/node", "ef", "recall", "QPS",
                "dist/q");
    for (const Best& b : summary) {
      if (b.ef == 0) {
        std::printf("%4zu %6zu %9.2f %8.2f %8.0f %6s\n", b.m, b.efc, b.build_s, b.mib, b.bytes_per_node, "none");
      } else {
        std::printf("%4zu %6zu %9.2f %8.2f %8.0f %6zu %9.4f %8.0f %10.1f\n", b.m, b.efc, b.build_s, b.mib,
                    b.bytes_per_node, b.ef, b.recall, b.qps, b.dist);
      }
    }
  } else {
    auto start = Clock::now();
    vsearch::NswIndex index(base.dim, vsearch::Metric::kL2,
                            vsearch::NswParams{.m = opt.ms.front(), .ef_construction = opt.efcs.front()});
    for (std::size_t i = 0; i < base.rows; ++i) index.add(i, base.row(i));
    std::printf("index     flat NSW, m=%zu max_degree=%zu efConstruction=%zu, build %.3f s\n", opt.ms.front(),
                index.params().max_degree, opt.efcs.front(), seconds_since(start));
    std::printf("search    k=%zu, %d timed passes per row, median pass\n", opt.k, opt.repeats);
    std::printf("%8s %10s %10s %12s\n", "efSearch", "recall@k", "QPS", "us/query");
    for (const std::size_t ef : opt.efs) {
      const Timed t = time_passes([&](std::span<const float> q) { return index.search(q, opt.k, ef); });
      std::printf("%8zu %10.4f %10.0f %12.1f\n", ef, vsearch::mean_recall_at_k(t.results, truth, opt.k), nq / t.median,
                  1e6 * t.median / nq);
    }
    deep.resize(queries.rows);
    for (std::size_t q = 0; q < queries.rows; ++q) deep[q] = index.search(queries.row(q), truth.dim, truth.dim);
  }

  if (!opt.save_truth.empty()) {
    vsearch::IntMatrix ours{queries.rows, truth.dim, {}};
    for (const auto& row : deep) {
      for (const auto& hit : row) ours.values.push_back(static_cast<std::int32_t>(hit.id));
    }
    vsearch::write_ivecs(opt.save_truth, ours);
    std::printf("saved     our ground truth (top-%zu) to %s\n", truth.dim, opt.save_truth.c_str());
  }
  std::printf("\nprocess   peak memory %.1f MiB (whole process, dataset included)\n", peak_process_mib());
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
