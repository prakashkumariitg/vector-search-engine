#!/usr/bin/env bash
# Downloads SIFT-small (10k base vectors, 100 queries, ground truth) from the TEXMEX corpus into data/siftsmall/.
# Verifies the archive's SHA-256 (recorded on the first download, 14 Dec 2026) before unpacking.
set -euo pipefail

URL="ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz"
SHA256="b8f1e59b20319ac44279d5251706909dd3a5b8ca5ce2a11ddb1e73902252770e"
DATA_DIR="$(cd "$(dirname "$0")/.." && pwd)/data"

mkdir -p "$DATA_DIR"
if [[ -f "$DATA_DIR/siftsmall/siftsmall_base.fvecs" ]]; then
  echo "already present: $DATA_DIR/siftsmall"
  exit 0
fi

archive="$DATA_DIR/siftsmall.tar.gz"
curl --fail --silent --show-error --max-time 300 -o "$archive" "$URL"
echo "$SHA256  $archive" | sha256sum --check --quiet
tar -xzf "$archive" -C "$DATA_DIR"
rm "$archive"
ls -l "$DATA_DIR/siftsmall"
