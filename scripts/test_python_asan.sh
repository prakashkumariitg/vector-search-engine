#!/usr/bin/env bash
# Runs the Python tests against a module built with AddressSanitizer + UBSan (inside WSL, after setup_wsl.sh).
# CPython itself isn't instrumented, so the ASan runtime is preloaded; leak checking is off because CPython keeps
# memory until exit on purpose. A use-after-free or overflow in the binding aborts the run with a report.
# --capture=sys: pytest's default fd capture swallows the report when ASan aborts the process, leaving a bare
# exit 1; with sys capture, stderr stays the terminal and the report shows.
# Optimised (RelWithDebInfo): every check stays, and the run takes about 2 minutes instead of 10+ for Debug.
set -euo pipefail
CLONE="${VSEARCH_WSL_CLONE:-$HOME/vector-search-engine}"
cmake -S "$CLONE" -B "$CLONE/build-asan" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVSEARCH_SANITIZE=ON \
  -DVSEARCH_BUILD_PYTHON=ON -DVSEARCH_BUILD_TESTS=OFF -DPython_EXECUTABLE="$CLONE/.venv/bin/python" > /dev/null
cmake --build "$CLONE/build-asan" > /dev/null
cd "$CLONE"
LD_PRELOAD="$(g++ -print-file-name=libasan.so) $(g++ -print-file-name=libubsan.so)" \
  ASAN_OPTIONS=detect_leaks=0 VSEARCH_BUILD_DIR="$CLONE/build-asan" \
  .venv/bin/python -m pytest -q -p no:cacheprovider --capture=sys "$@"
