// The README's usage example as a complete program. CI builds and runs it as a test, so the README can't drift
// from the real API: if this stops compiling or its checks fail, the build fails.

#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

#include "vsearch/hnsw_index.hpp"

int main() {
  constexpr std::size_t kDim = 128;
  std::mt19937 rng(7);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  auto random_vector = [&] {
    std::vector<float> v(kDim);
    for (float& x : v) x = gauss(rng);
    return v;
  };

  // --- as in the README ---
  vsearch::HnswIndex index(/*dim=*/kDim, vsearch::Metric::kL2, {.m = 16, .ef_construction = 200});
  for (vsearch::VectorId id = 0; id < 1000; ++id) index.add(id, random_vector());
  const std::vector<float> query = random_vector();
  auto hits = index.search(query, /*k=*/10, /*ef=*/40);  // closest first: hits[i].id, hits[i].distance

  const auto path = std::filesystem::temp_directory_path() / "vsearch_quickstart.idx";
  index.save(path);                              // writes a .tmp file, then renames it over the target
  auto loaded = vsearch::HnswIndex::load(path);  // throws vsearch::FormatError on a damaged file
  // --- end of the README part ---

  std::filesystem::remove(path);
  const bool same = loaded.search(query, 10, 40) == hits;
  std::printf("%zu vectors; nearest id %llu at distance %.3f; loaded index answers the same: %s\n", index.size(),
              static_cast<unsigned long long>(hits.front().id), hits.front().distance, same ? "yes" : "NO");
  return hits.size() == 10 && same ? 0 : 1;
}
