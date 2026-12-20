#!/usr/bin/env bash
# Downloads SIFT-1M (1M base vectors, 10k queries, top-100 ground truth, 100k learning vectors) from the TEXMEX
# corpus into data/sift/: a 168 MB archive, 577 MB unpacked. TEXMEX publishes no checksums, so the SHA-256 below
# was recorded on the first download (20 Dec 2026) and is checked before unpacking: it catches a changed or
# corrupt file later, not a bad first download. The data itself is checked by tests/test_sift1m.cpp (shape, value
# range, and brute force reproducing the official ground truth on a sample of queries).
set -euo pipefail
URL="ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
SHA256="92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a"
DATA_DIR="$(cd "$(dirname "$0")/.." && pwd)/data"
mkdir -p "$DATA_DIR"
if [[ -f "$DATA_DIR/sift/sift_base.fvecs" ]]; then
  echo "already present: $DATA_DIR/sift"
  exit 0
fi
archive="$DATA_DIR/sift.tar.gz"
curl --fail --silent --show-error --max-time 1800 -o "$archive" "$URL"
echo "$SHA256  $archive" | sha256sum --check --quiet
tar -xzf "$archive" -C "$DATA_DIR"
rm "$archive"
ls -l "$DATA_DIR/sift"
