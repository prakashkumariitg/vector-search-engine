// vsearch_bench: load a dataset in fvecs/ivecs form, build an index, time the queries, report recall.
//
//   vsearch_bench [--data PREFIX] [--k K] [--repeats N] [--save-truth FILE]
//
// PREFIX names the files PREFIX_base.fvecs, PREFIX_query.fvecs, PREFIX_groundtruth.ivecs
// (default data/siftsmall/siftsmall). Single thread. Times only the searches: one warm-up pass,
// then N timed passes over all queries; reports the median pass.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "vsearch/brute_force_index.hpp"
#include "vsearch/recall.hpp"
#include "vsearch/vecs_io.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  std::string prefix = "data/siftsmall/siftsmall";
  std::size_t k = 10;
  int repeats = 5;
  std::string save_truth;
};

[[noreturn]] void usage(const char* why) {
  std::fprintf(stderr, "error: %s\nusage: vsearch_bench [--data PREFIX] [--k K] [--repeats N] "
                       "[--save-truth FILE]\n", why);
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
    else usage(("unknown argument " + a).c_str());
  }
  if (o.k == 0 || o.repeats < 1) usage("k and repeats must be at least 1");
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

  auto start = Clock::now();
  vsearch::BruteForceIndex index(base.dim, vsearch::Metric::kL2);
  for (std::size_t i = 0; i < base.rows; ++i) index.add(i, base.row(i));
  std::printf("index     brute force, build %.3f s\n", seconds_since(start));

  // One pass searches every query. Search for the truth's full depth once, for recall at several k.
  auto run_pass = [&](std::size_t k) {
    std::vector<std::vector<vsearch::SearchResult>> results(queries.rows);
    for (std::size_t q = 0; q < queries.rows; ++q) results[q] = index.search(queries.row(q), k);
    return results;
  };
  run_pass(opt.k);  // warm-up: caches, page faults

  std::vector<double> pass_seconds;
  std::vector<std::vector<vsearch::SearchResult>> results;
  for (int r = 0; r < opt.repeats; ++r) {
    start = Clock::now();
    results = run_pass(opt.k);
    pass_seconds.push_back(seconds_since(start));
  }
  std::sort(pass_seconds.begin(), pass_seconds.end());
  const double median = pass_seconds[pass_seconds.size() / 2];
  const double qps = static_cast<double>(queries.rows) / median;
  std::printf("search    k=%zu, %d timed passes, median %.4f s/pass (min %.4f, max %.4f)\n", opt.k,
              opt.repeats, median, pass_seconds.front(), pass_seconds.back());
  std::printf("speed     %.0f QPS, %.1f us/query (single thread)\n", qps, 1e6 / qps);
  std::printf("recall@%zu %.4f\n", opt.k, vsearch::mean_recall_at_k(results, truth, opt.k));

  const auto deep = run_pass(truth.dim);
  std::printf("recall    @1 %.4f   @10 %.4f   @%zu %.4f\n", vsearch::mean_recall_at_k(deep, truth, 1),
              vsearch::mean_recall_at_k(deep, truth, std::min<std::size_t>(10, truth.dim)), truth.dim,
              vsearch::mean_recall_at_k(deep, truth, truth.dim));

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
