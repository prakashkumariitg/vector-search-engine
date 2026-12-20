#!/usr/bin/env bash
# Sets up the Linux side for the Python bindings and benchmarks (ADR 0018), inside WSL2 Ubuntu.
#
#   bash /mnt/c/dev/cv-projects/3-vector-search-engine/scripts/setup_wsl.sh [WINDOWS_REPO]
#
# 1. Installs the build packages with apt (asks for your sudo password, once, only if some are missing).
# 2. Clones the Windows repo into ~/vector-search-engine (the Linux file system: builds on /mnt/c are several
#    times slower). Its origin is the Windows repo, so: commit on Windows, `git pull` here; push from Windows.
# 3. Creates .venv in the clone with the pinned packages from python/requirements.txt.
# 4. Downloads SIFT-small (SHA-256 checked), builds Release with Ninja (C++ and the Python module), runs every
#    C++ test and the Python tests.
# Safe to re-run: each step skips what is already done. If the pull changes this script, it restarts itself.
set -euo pipefail

REPO_WIN="${1:-/mnt/c/dev/cv-projects/3-vector-search-engine}"
CLONE="${VSEARCH_WSL_CLONE:-$HOME/vector-search-engine}"

step() { printf '\n== %s\n' "$*"; }

step "packages"
need=(g++ cmake ninja-build python3-venv python3-dev git curl)
missing=()
for p in "${need[@]}"; do dpkg -s "$p" > /dev/null 2>&1 || missing+=("$p"); done
if ((${#missing[@]})); then
  echo "installing: ${missing[*]}"
  sudo apt-get update -q
  sudo apt-get install -y -q "${missing[@]}"
else
  echo "all present"
fi

step "clone"
if [[ -d "$CLONE/.git" ]]; then
  before=$(git -C "$CLONE" rev-parse HEAD)
  git -C "$CLONE" pull --ff-only
  # bash has already read part of this file: if the pull changed it, start again with the new version.
  if [[ -z "${VSEARCH_SETUP_RESTARTED:-}" ]] && ! git -C "$CLONE" diff --quiet "$before" HEAD -- scripts/setup_wsl.sh; then
    echo "setup_wsl.sh changed in the pull: restarting with the new version"
    VSEARCH_SETUP_RESTARTED=1 exec bash "$CLONE/scripts/setup_wsl.sh" "$@"
  fi
else
  git clone "$REPO_WIN" "$CLONE"
fi

step "python venv"
[[ -x "$CLONE/.venv/bin/python" ]] || python3 -m venv "$CLONE/.venv"
"$CLONE/.venv/bin/python" -m pip install -q --upgrade pip
"$CLONE/.venv/bin/python" -m pip install -q -r "$CLONE/python/requirements.txt"

step "data"
"$CLONE/scripts/download_siftsmall.sh"

step "build and test"
cmake -S "$CLONE" -B "$CLONE/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DVSEARCH_BUILD_PYTHON=ON \
  -DPython_EXECUTABLE="$CLONE/.venv/bin/python" > /dev/null
cmake --build "$CLONE/build" 2>&1 | tee "$CLONE/build/build.log" | tail -1
warnings=$(grep -ci "warning" "$CLONE/build/build.log" || true)
echo "compiler warnings: $warnings"
ctest --test-dir "$CLONE/build" --output-on-failure | grep -E "tests passed|tests failed|did not run|Disabled"
(cd "$CLONE" && .venv/bin/python -m pytest -q | tail -3)

step "environment"
echo "$(. /etc/os-release && echo "$PRETTY_NAME"); kernel $(uname -r); $(g++ --version | head -1); $(cmake --version | head -1)"
"$CLONE/.venv/bin/python" - << 'PY'
import sys, sysconfig, numpy, hnswlib, pybind11
print(f"Python {sys.version.split()[0]} (extension suffix {sysconfig.get_config_var('EXT_SUFFIX')}); "
      f"numpy {numpy.__version__}; pybind11 {pybind11.__version__}; hnswlib imports OK")
PY
