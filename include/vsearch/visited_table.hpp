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
#include <memory>
#include <mutex>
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

// Visited tables for concurrent searches: a search borrows one and gives it back, so each table is used by one
// thread at a time and is reused (no allocation per query once warm). At most one table per thread that searched
// at the same time. Replaced a `thread_local` table (ADR 0024): MinGW-w64 GCC 14 corrupts the heap when a thread
// with a thread_local object that has a destructor exits; hnswlib uses a pool for the same job.
//
// Scratch only: copying or moving an index gives the new one an empty pool.
class VisitedPool {
 public:
  VisitedPool() = default;
  VisitedPool(const VisitedPool& /*other*/) {}
  VisitedPool(VisitedPool&& /*other*/) noexcept {}
  VisitedPool& operator=(const VisitedPool& /*other*/) { return *this; }
  VisitedPool& operator=(VisitedPool&& /*other*/) noexcept { return *this; }
  ~VisitedPool() = default;

  // A borrowed table, returned to the pool when the lease ends.
  class Lease {
   public:
    Lease(VisitedPool& pool, std::unique_ptr<VisitedTable> table) : pool_(&pool), table_(std::move(table)) {}
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() { pool_->give_back(std::move(table_)); }
    VisitedTable& operator*() const { return *table_; }

   private:
    VisitedPool* pool_;
    std::unique_ptr<VisitedTable> table_;
  };

  Lease borrow() {
    std::unique_ptr<VisitedTable> table;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (!free_.empty()) {
        table = std::move(free_.back());
        free_.pop_back();
      }
    }
    if (!table) table = std::make_unique<VisitedTable>();  // allocate outside the lock
    return Lease(*this, std::move(table));
  }

  // Tables currently waiting in the pool (tests).
  std::size_t idle() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return free_.size();
  }

 private:
  void give_back(std::unique_ptr<VisitedTable> table) {
    const std::lock_guard<std::mutex> lock(mutex_);
    free_.push_back(std::move(table));
  }

  mutable std::mutex mutex_;
  std::vector<std::unique_ptr<VisitedTable>> free_;
};

}  // namespace vsearch
