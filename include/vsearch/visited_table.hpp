#pragma once
// "Have I seen this node in the current search?", for graph search. Replaces an unordered_set: on SIFT-small
// that set cost ~45% of search time (hashing, one allocation per visited node). Day 10, ADR 0010.
//
// One mark per node. A search calls start(), which bumps a counter (the epoch); a node counts as visited only
// if its mark equals the current epoch. So start() "clears" every mark without writing any of them. When the
// 32-bit epoch wraps around (after ~4 billion searches) the marks are zeroed once.
//
// Not thread-safe: one table per thread (or per writer). Grows on demand, so it never needs to know n up front.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vsearch {

class VisitedTable {
 public:
  explicit VisitedTable(std::size_t capacity = 0) : marks_(capacity, 0) {}

  // Begin a new search: every node becomes unvisited.
  void start() {
    if (++epoch_ == 0) {  // wrapped: old marks could now match; zero them once
      std::fill(marks_.begin(), marks_.end(), 0);
      epoch_ = 1;
    }
  }

  // Marks `node` visited; returns true if it wasn't already (in this search).
  bool first_visit(std::uint32_t node) {
    if (node >= marks_.size()) marks_.resize(static_cast<std::size_t>(node) * 2 + 1, 0);
    if (marks_[node] == epoch_) return false;
    marks_[node] = epoch_;
    return true;
  }

  std::uint32_t epoch() const { return epoch_; }
  // Tests only: reaching the wrap honestly takes 4 billion searches.
  void set_epoch_for_testing(std::uint32_t epoch) { epoch_ = epoch; }

 private:
  std::vector<std::uint32_t> marks_;
  std::uint32_t epoch_ = 0;
};

}  // namespace vsearch
