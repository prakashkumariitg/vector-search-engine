# 16. Binary save and load: versioned, checksummed, checked on every load

Date: 29 Dec 2026 (done 16 Dec) · Status: accepted

**Later changes** (the decision below is kept as it was made): [ADR 0031](0031-quantized-graph-search.md) int8 codes
aren't saved (quantize again after loading); [ADR 0032](0032-codes-only-and-where-int8-pays.md) `save` throws once the
float vectors are dropped; [ADR 0033](0033-tombstone-deletes.md) `save` throws while any vector is deleted (format v1
has no deletion marks).

## Context

Building the 200k index takes 138 s, and SIFT-1M will take far longer. A usable index must survive a restart. The
writer is our own code, but the file read back may be truncated, from another version, not ours at all, or damaged
on disk. A half-loaded HNSW index is worse than a crash: it answers queries, wrongly.

## Decision

- **Format version 1**, every number little-endian and fixed width (`u32`, `u64`, float32 as IEEE bits), encoded
  byte by byte with shifts so the host's byte order doesn't matter. The layout is documented next to `save()` in
  `hnsw_index.hpp`: a 96-byte header, then ids and levels, link lists, vectors, and an 8-byte checksum.
- **Magic `89 56 53 48 0D 0A 1A 0A`** (the PNG trick): a text-mode copy (`\n` → `\r\n`) or a 7-bit channel breaks
  it at byte 0, so the error is "not our file", not a confusing failure deep inside.
- **A version field from day one:** without it the format could never change safely. Load refuses any version
  other than 1 with a clear message.
- **Read in this order:** magic, version, header values, **sizes against the file length before allocating**
  (divisions, not multiplications, so a hostile count can't overflow), each field with a bounds check naming the
  byte offset, the checksum, no trailing bytes, then **`check()`: all 8 invariant rules** (ADR 0012). Any failure
  throws `vsearch::FormatError`. A missing file is a plain `std::runtime_error`: it isn't damaged, just absent.
- **Two layers, two jobs.** The FNV-1a checksum catches *accidental* damage. The checker catches a *wrong but
  consistent* file (a buggy writer or a future version): its checksum is valid. The tests corrupt a field and then
  fix the checksum to prove the checker layer works on its own.
- **Duplicate ids are left to rule 8.** The loader builds the id map and lets `check()` report "id map has 19
  entries for 20 ids". Rule 8 had no test until now: building through `add()` can never break it, a file can.
- **Atomic save:** write `path.tmp`, close it (a full disk shows up here), rename it over `path`. A crash mid-save
  leaves the old file intact.
- **Same random stream after loading:** the file records how many levels were drawn, and load skips that many
  (`mt19937_64::discard`). Load + add builds byte-for-byte the same index as never saving (tested). Draws > count
  is rejected, so a corrupt value can't make `discard` run for years.
- **Whole-file buffers** on save and load: simple and fast, but memory peaks at about twice the file size during a
  load. Fine at 100 MB; streaming or memory-mapping is the option at SIFT-1M scale and beyond.

## Measured

Release, single thread, quiet machine; M = 16, efC = 200. Recall and distance counts are **identical** after
loading, at every efSearch, on both datasets.

| Dataset | File | Save | Build | Load |
|---|---|---|---|---|
| SIFT-small (10k × 128) | 5.7 MiB | 0.02 s | 3.2 s | **0.034 s** (≈ 90× faster) |
| 200k × 128 clustered | 113.5 MiB | 0.41 s | 138 s | **0.45 s** (≈ 300× faster) |

The first 200k load took 0.70 s. Split: read 0.05 s, checksum 0.19 s, **invariant check 0.34 s**, parsing and
building ~0.12 s. The checker allocated a `std::unordered_set` per list for rule 3 (213,000 lists). A sorted copy
in one reused buffer brought the check to 0.10 s and the load to 0.45 s. The checksum is now the largest part:
FNV-1a takes one byte per step, each waiting on the last multiply (~1.7 ns/byte). CRC32C in hardware or xxHash
would be about 10× faster, but changes the format: a version 2 decision, not worth it at this size.

(Timing trap met on the way: a first measurement of the checksum loop read 0.000 s because its result was never
used and the compiler deleted the loop. Keep every timed result live.)

## Tested (`tests/test_save_load.cpp`, 19 tests)

Round trip for all three metrics (same answers and distance counts); re-saving gives the same bytes; header bytes
pinned; empty index; load + add equals never saving; file save over an existing file leaves no `.tmp`; missing
file. Rejected: wrong magic (including a simulated text-mode copy), unknown version, **truncation at every
length**, **every single damaged byte**, trailing bytes, huge count and huge dim, bad header values, too many
links, NaN and unnormalised cosine vectors, and, with valid checksums, a link to a missing node (rule 4), a
self-link (rule 2) and a duplicate id (rule 8).

## Planted bugs (8, all caught)

1. Writer and reader both switched to big-endian: **every round-trip test passed**; caught by the pinned header
   bytes and the tests that write fields with their own little-endian helper. A round trip can't see a change
   made on both sides; old files would be misread.
2. No size check before allocating: caught by the huge-count test, and by the damaged-byte sweep (one flipped
   byte in the count made the loader try a huge allocation instead of failing cleanly).
3. Level draws not skipped: load + add and re-save tests.
4. No `check()` after load: the rule 2, 4 and 8 tests.
5. Checksum never compared: only the damaged-byte sweep.
6. Trailing bytes allowed: the extra-bytes test.
7. Rule 3 without the sort (only adjacent duplicates found): **survived at first**. The checker's duplicate case
   was `{0, 0}`. Added `{0, 2, 0}`; now caught.
8. Link count allowed up to cap + 1: the too-many-links test.

## Consequences

- An index is built once and loaded in well under a second. The bench has `--save-index` / `--load-index`.
- Any future format change needs a version bump, and the pinned-header test fails until it gets one.
- Not done: memory-mapped loading (zero-copy), a faster checksum, compatibility with hnswlib's files.
