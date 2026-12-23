Where vsearch's instructions go: `perf record -e instructions:u` on the frame-pointer build (build-prof), SIFT-1M
loaded from data/sift/profile-m16-efc200.vsidx, efSearch 80, 10 passes, pinned to CPU 2, prefetch 8 lines
(3,282 QPS, recall 0.9740). Self samples by symbol (`perf report --sort sym`), as printed:

| share of all instruction samples | symbol |
|---:|---|
| 38.66% | vsearch::detail::l2_squared_avx2 |
| 27.28% | vsearch::HnswIndex::search (search_layer, first_visit, offer inlined into it) |
| 8.24% | vsearch::HnswIndex::load (loading: not search) |
| 7.06% | vsearch::LayeredGraph::slot_of (not inlined) |
| 4.79% | vsearch::check_graph (loading: not search) |
| 4.14% | std::__adjust_heap (the heaps) |
| 3.69% | vsearch::closer (the heap comparator, not inlined) |
| 1.09% | search_layer (the part not inlined) |
| 0.99% | vsearch::(anonymous namespace)::active (kernel dispatch, called per distance) |
| 0.90% | vsearch::l2_squared (the wrapper that dispatches) |

Search is ~86% of the samples (the rest is loading). Within search: distance ~47%, the inlined loop ~32%, heap ~10%,
neighbour-list lookup ~8%.
