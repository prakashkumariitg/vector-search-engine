# 3. A strict fvecs/ivecs loader; the dataset pinned by checksum

Date: 15 Dec 2026 (done 14 Dec) · Status: accepted

## Context

Every recall number in this project is computed from files in the TEXMEX fvecs/ivecs format (SIFT-small now,
SIFT-1M later). The format has no header, no checksum and no row count: each row is an int32 dimension followed by
that many 4-byte values. A truncated download or the wrong file still "loads" if the reader trusts it, and the
damage shows up days later as a recall number that is quietly wrong.

## Decision

- **Fail at the first bad row**, naming the file, the row and the bytes missing: a row cut short, a file ending
  inside the dimension field, a dimension different from row 0's, or a dimension outside 1..65536 (garbage bytes
  read as an integer must not allocate gigabytes). An empty file is valid: 0 rows.
- **One contiguous buffer**, each row read straight into place; reserved once from the file size.
- **Binary mode**, and a compile-time check that the CPU is little-endian, which the format assumes.
- **`max_rows`** to read a prefix (SIFT-1M subsets later).
- **The dataset is downloaded by a script, never committed**, and its archive is verified against a SHA-256
  recorded on the first download.
- **MinGW builds link the C++ runtime statically.** Git for Windows puts its own `libstdc++-6.dll` first on PATH;
  the test exe loaded it and failed at start-up (0xc0000139, a missing entry point) once the code used
  `std::filesystem`. Static linking makes the exe independent of PATH order.

## Consequences

- Tests cover the documented bytes, write-then-read, every failure above, and the real SIFT-small (file sizes,
  shapes, values 0..255, ground-truth ids in range; skipped when the data isn't downloaded, as in CI).
- Four planted bugs were each caught. Text mode instead of binary was at first caught only by the real-data test,
  which CI skips, so a unit test with bytes that Windows text mode changes (`0D 0A`, `1A`) was added.
- MinGW executables are ~1–2 MB larger. Irrelevant here.
