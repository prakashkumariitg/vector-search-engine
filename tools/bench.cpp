// vsearch_bench: load a dataset in fvecs/ivecs form, build an index, time the queries, report recall.
//
//   vsearch_bench [--data PREFIX] [--k K] [--repeats N] [--save-truth FILE]
//                 [--index brute|nsw|hnsw] [--m M] [--efc EF_CONSTRUCTION] [--ef EF1,EF2,...]
//
// PREFIX names the files PREFIX_base.fvecs, PREFIX_query.fvecs, PREFIX_groundtruth.ivecs
// (default data/siftsmall/siftsmall). Single thread. Times only the searches: one warm-up pass,
// then N timed passes over all queries; reports the median pass. For nsw/hnsw, one row per efSearch value;
// hnsw also reports distance computations per query (exact, unlike time).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <span>
#include <string>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/hnsw_index.hpp"
#include "vsearch/nsw_index.hpp"
#include "vsearch/recall.hpp"
#include "vsearch/vecs_io.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  std::string prefix = "data/siftsmall/siftsmall";
  std::size_t k = 10;
  int repeats = 5;
  std::string save_truth;
  std::string index = "brute";
  std::size_t m = 16;
  std::size_t efc = 200;
  std::vector<std::size_t> efs{10, 20, 40, 80, 160};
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
  std::fprintf(stderr, "error: %s\nusage: vsearch_bench [--data PREFIX] [--k K] [--repeats N] "
                       "[--save-truth FILE] [--index brute|nsw|hnsw] [--m M] [--efc N] [--ef A,B,...]\n", why);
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
    if (a == "--data") o.prefix = value();
    else if (a == "--k") o.k = std::stoul(value());
    else if (a == "--repeats") o.repeats = std::stoi(value());
    else if (a == "--save-truth") o.save_truth = value();
    else if (a == "--index") o.index = value();
    else if (a == "--m") o.m = std::stoul(value());
    else if (a == "--efc") o.efc = std::stoul(value());
    else if (a == "--ef") o.efs = parse_list(value());
    else usage(("unknown argument " + a).c_str());
  }
  if (o.k == 0 || o.repeats < 1) usage("k and repeats must be at least 1");
  if (o.index != "brute" && o.index != "nsw" && o.index != "hnsw") usage("--index must be brute, nsw or hnsw");
  return o;
}

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

}  // namespace

int main(int argc, char** argv) try {
  const Options opt = parse(argc, argv);
  const auto base = vsearch::read_fvecs(opt.prefix + "_base.fvecs");
  const auto queries = vsearch::read_fvecs(opt.prefix + "_query.fvecs");
  const auto truth = vsearch::read_ivecs(opt.prefix + "_groundtruth.ivecs");
  if (base.dim != queries.dim) usage("base and query dimensions differ");
  if (opt.k > truth.dim) usage("k is larger than the ground truth's row length");

  std::printf("dataset   %s: %zu base x %zu dims, %zu queries, truth top-%zu\n", opt.prefix.c_str(),
              base.rows, base.dim, queries.rows, truth.dim);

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
  const double nq = static_cast<double>(queries.rows);
  std::vector<std::vector<vsearch::SearchResult>> deep;  // top-(truth depth), for --save-truth

  if (opt.index == "brute") {
    auto start = Clock::now();
    vsearch::BruteForceIndex index(base.dim, vsearch::Metric::kL2);
    for (std::size_t i = 0; i < base.rows; ++i) index.add(i, base.row(i));
    std::printf("index     brute force, build %.3f s\n", seconds_since(start));

    const Timed t = time_passes([&](std::span<const float> q) { return index.search(q, opt.k); });
    const double qps = nq / t.median;
    std::printf("search    k=%zu, %d timed passes, median %.4f s/pass (min %.4f, max %.4f)\n", opt.k,
                opt.repeats, t.median, t.min, t.max);
    std::printf("speed     %.0f QPS, %.1f us/query (single thread)\n", qps, 1e6 / qps);
    std::printf("recall@%zu %.4f\n", opt.k, vsearch::mean_recall_at_k(t.results, truth, opt.k));

    deep.resize(queries.rows);
    for (std::size_t q = 0; q < queries.rows; ++q) deep[q] = index.search(queries.row(q), truth.dim);
    std::printf("recall    @1 %.4f   @10 %.4f   @%zu %.4f\n", vsearch::mean_recall_at_k(deep, truth, 1),
                vsearch::mean_recall_at_k(deep, truth, std::min<std::size_t>(10, truth.dim)), truth.dim,
                vsearch::mean_recall_at_k(deep, truth, truth.dim));
  } else if (opt.index == "hnsw") {
    auto start = Clock::now();
    vsearch::HnswIndex index(base.dim, vsearch::Metric::kL2,
                             vsearch::HnswParams{.m = opt.m, .ef_construction = opt.efc});
    for (std::size_t i = 0; i < base.rows; ++i) index.add(i, base.row(i));
    const auto& g = index.graph();
    std::printf("index     HNSW, m=%zu caps %zu/%zu efConstruction=%zu seed=%llu, build %.3f s, layers", opt.m,
                index.params().max_degree, index.params().max_degree0, opt.efc,
                static_cast<unsigned long long>(index.params().seed), seconds_since(start));
    for (int l = 0; l <= g.max_level(); ++l) std::printf(" %zu", g.layer_size(l));
    std::printf("\nsearch    k=%zu, %d timed passes per row, median pass\n", opt.k, opt.repeats);
    std::printf("%8s %10s %10s %12s %14s\n", "efSearch", "recall@k", "QPS", "us/query", "dist/query");
    for (const std::size_t ef : opt.efs) {
      const Timed t = time_passes([&](std::span<const float> q) { return index.search(q, opt.k, ef); });
      std::size_t work = 0;
      for (std::size_t q = 0; q < queries.rows; ++q) {
        vsearch::SearchStats stats;
        index.search(queries.row(q), opt.k, ef, &stats);
        work += stats.distance_computations;
      }
      std::printf("%8zu %10.4f %10.0f %12.1f %14.1f\n", ef, vsearch::mean_recall_at_k(t.results, truth, opt.k),
                  nq / t.median, 1e6 * t.median / nq, static_cast<double>(work) / nq);
    }
    deep.resize(queries.rows);
    for (std::size_t q = 0; q < queries.rows; ++q) deep[q] = index.search(queries.row(q), truth.dim, truth.dim);
  } else {
    auto start = Clock::now();
    vsearch::NswIndex index(base.dim, vsearch::Metric::kL2,
                            vsearch::NswParams{.m = opt.m, .ef_construction = opt.efc});
    for (std::size_t i = 0; i < base.rows; ++i) index.add(i, base.row(i));
    std::printf("index     flat NSW, m=%zu max_degree=%zu efConstruction=%zu, build %.3f s\n", opt.m,
                index.params().max_degree, opt.efc, seconds_since(start));
    std::printf("search    k=%zu, %d timed passes per row, median pass\n", opt.k, opt.repeats);
    std::printf("%8s %10s %10s %12s\n", "efSearch", "recall@k", "QPS", "us/query");
    for (const std::size_t ef : opt.efs) {
      const Timed t = time_passes([&](std::span<const float> q) { return index.search(q, opt.k, ef); });
      std::printf("%8zu %10.4f %10.0f %12.1f\n", ef, vsearch::mean_recall_at_k(t.results, truth, opt.k),
                  nq / t.median, 1e6 * t.median / nq);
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
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
