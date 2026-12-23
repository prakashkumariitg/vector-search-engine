#pragma once
// A software prefetch hint (ADR 0028): start loading the cache line at `p` into the caches, without waiting for it.
// Never faults and never changes a result; on a compiler without a prefetch builtin it does nothing.

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace vsearch {

inline void prefetch_read(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 0, 3);  // read, keep in all cache levels
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#else
  (void)p;
#endif
}

}  // namespace vsearch
