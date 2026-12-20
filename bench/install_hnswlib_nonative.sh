#!/usr/bin/env bash
# Builds hnswlib 0.8.0 (the version in python/requirements.txt) without -march=native into .hnswlib-nonative/, for
# bench/compare.py's "hnswlib-nonative" entry. Its setup.py then compiles with -O3 only: the SSE distance code
# stays (every x86-64 CPU has SSE), the AVX code is left out. Run inside WSL, after scripts/setup_wsl.sh.
# Verifies the result: the native build's machine code uses AVX's ymm registers; this one must not.
set -euo pipefail
CLONE="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="$CLONE/.hnswlib-nonative"
rm -rf "$TARGET"
HNSWLIB_NO_NATIVE=1 "$CLONE/.venv/bin/python" -m pip install -q --no-cache-dir --no-deps --no-binary hnswlib \
  --target "$TARGET" hnswlib==0.8.0
so=$(ls "$TARGET"/hnswlib*.so)
native=$("$CLONE/.venv/bin/python" -c "import hnswlib; print(hnswlib.__file__)")
count() { objdump -d --no-show-raw-insn "$1" | grep -c ymm || true; }
echo "instructions using ymm (AVX) registers: native build $(count "$native"), this build $(count "$so")"
[[ $(count "$so") -eq 0 ]] || { echo "error: the no-native build still uses AVX" >&2; exit 1; }
