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
export LD_PRELOAD="$(g++ -print-file-name=libasan.so) $(g++ -print-file-name=libubsan.so)"
export VSEARCH_BUILD_DIR="$CLONE/build-asan"
# The end-to-end comparison test also runs hnswlib, and hnswlib 0.8.0 has its own allocation mismatch: knnQuery
# allocates its result arrays with new[] and the pybind11 capsule that owns them frees with delete
# (python_bindings/bindings.cpp:636). That is not our code, so that one test runs with only this check turned off;
# everything else runs with every check on. Found at gate B4, when the test (added in session 5) first ran here.
E2E=python/tests/test_compare.py::test_end_to_end_both_libraries
if [ $# -eq 0 ]; then
  ASAN_OPTIONS=detect_leaks=0 .venv/bin/python -m pytest -q -p no:cacheprovider --capture=sys --deselect "$E2E"
  ASAN_OPTIONS=detect_leaks=0:alloc_dealloc_mismatch=0 \
    .venv/bin/python -m pytest -q -p no:cacheprovider --capture=sys "$E2E"
else
  ASAN_OPTIONS=detect_leaks=0 .venv/bin/python -m pytest -q -p no:cacheprovider --capture=sys "$@"
fi
