#!/usr/bin/env bash
# Re-runs every number the README reports, from this clone, in one go (B-final; ADR 0035). Linux / WSL2.
#
#   bash scripts/reproduce_all.sh [--list] [--only STEP,STEP...] [OUT]     (default OUT: results/reproduce-YYYYMMDD)
#
# Run it from the root of a clone set up by scripts/setup_wsl.sh (the Release build in build/ with the Python module,
# .venv with the pinned packages), on a quiet machine: about 5 hours on an 8-core laptop, most of it timed. Needs perf
# for the profiling steps (Ubuntu: linux-tools-generic) and the network once (SIFT-1M if absent, 168 MB; FlameGraph).
#
# Each step writes into OUT/STEP/ (its log in OUT/STEP/log.txt) and marks itself finished with OUT/STEP/.done. A
# rerun skips finished steps and starts an unfinished one again from an empty folder, so no step mixes two sessions.
# Before each timed step the CPU load is logged to OUT/load.log: Linux's 1-minute average and, in WSL, Windows' own
# load (a Windows program is invisible to Linux). Above 20% the step waits up to 10 minutes for it to fall, then runs
# anyway and says so in the log. Data files are checked against the SHA-256 values below (recorded at gates B6 and
# B8), whether downloaded or copied. A clone with local changes is refused: its numbers couldn't be reproduced.
# Every text file written has the clone's path replaced by "." (results get published; the last step checks).
set -euo pipefail

cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=""
ONLY=""
LIST=0
while (($#)); do
  case "$1" in
    --list) LIST=1 ;;
    --only) ONLY="$2"; shift ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) OUT="$1" ;;
  esac
  shift
done
OUT="${OUT:-results/reproduce-$(date +%Y%m%d)}"

# name | timed (waits for a quiet machine) | what it reproduces (README section)
STEPS=(
  "environment|0|commit, compilers, packages, CPU (written first, checked by the gate)"
  "data|0|SIFT-small, SIFT-1M and the clustered 100k set, by SHA-256"
  "tests|0|test counts: ctest with each kernel, pytest, the demo (How it's checked)"
  "sanitizers|0|ThreadSanitizer, -march=x86-64-v3 with each kernel, Python under ASan + UBSan"
  "old-benches|0|the bench before the AVX2 kernels (3addb9f) and before prefetching (056bcfa)"
  "indexes|1|the saved SIFT-1M indexes (one build thread, deterministic; 16) and the 100k index"
  "compare-1thread|1|vs hnswlib and FAISS, one search thread (At a glance; Against hnswlib and FAISS)"
  "compare-16threads|1|the same on 16 threads"
  "prefetch-ab|1|prefetching: 0, 1 and 8 lines per vector against the old one-pass loop"
  "profile|1|perf counters per query, call stacks, flamegraph (IPC, lines from RAM)"
  "profile-libraries|1|the same counters for all three libraries (Why vsearch is (and isn't) behind)"
  "kernels|1|old loop, 32-lane scalar, AVX2 (Distance kernels)"
  "quantization-study|0|int8 recall by brute force (deterministic)"
  "quantization-graph|1|int8 in the graph: float32, codes only, re-rank 20 and 1000, one thread"
  "quantization-1thread|1|where int8 pays: SIFT-small, clustered 100k, SIFT-1M, one thread, codes only included"
  "quantization-16threads|1|the same for 100k and SIFT-1M on 16 threads"
  "deletes|1|tombstones: 10% and 30% deleted"
  "threads|1|search on 1-16 threads, and latency (Concurrent search)"
  "sift1m-detail|1|SIFT-1M on one thread: 3 builds, recall, QPS, memory, brute force (SIFT-1M in detail)"
  "build-threads|1|parallel build on 1, 4, 8 and 16 threads (Parallel build)"
  "privacy|0|no home directory paths in anything written"
)

if ((LIST)); then
  for s in "${STEPS[@]}"; do IFS='|' read -r name timed what <<< "$s"; printf '%-24s %s%s\n' "$name" "$what" \
    "$([[ $timed == 1 ]] && echo '  [timed]')"; done
  exit 0
fi

declare -A SHA256=(
  [data/siftsmall/siftsmall_base.fvecs]=1e90414a3254361aba48a0d58e461f7661fb135dabb3da985290e94de8f60fe0
  [data/siftsmall/siftsmall_query.fvecs]=095af38bda2741be721447ba97e9286fa918ece946be92a9ae133276eddc1a10
  [data/siftsmall/siftsmall_groundtruth.ivecs]=b0717bf276111a166f14dcc2653fd04465b2afd6d34c72be641b622cf99f95ae
  [data/siftsmall/siftsmall_learn.fvecs]=8e232080ad8b4b07024c51b9b1933346d62e70fa2560ad184e697d40277a9a15
  [data/sift/sift_base.fvecs]=21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816
  [data/sift/sift_query.fvecs]=f7fc9be140accdfd64116c2fa2365ecdb69b8f084970c6b0532db5ff79ac8fdc
  [data/sift/sift_groundtruth.ivecs]=2b71de0a8d5a83e6a84eec3e23fb8b611d8801dd9b3a6cd62f070ab65ea65f4f
  [data/clustered100k/clustered100k_base.fvecs]=ba634838c0f37a8b906c6c512c60e748f6c80fc9b847e7494234d8f31acc1db3
  [data/clustered100k/clustered100k_query.fvecs]=c2f8a494d33a4cf5566a67f69d0b84e6887d74bbc9d6ea233ddeda7ef0b3d825
  [data/clustered100k/clustered100k_groundtruth.ivecs]=65f385c8af5880b6e3cd70b3e23d79d7569befc5f133bd7010b3b12966d35569
)
OLD_KERNELS=3addb9f   # the commit before the AVX2 kernels (ADR 0023)
OLD_PREFETCH=056bcfa  # the commit before prefetching (ADR 0028)
INDEX_1T=data/sift/sift-m16-efc200.vsidx      # one build thread: the same graph on every run (kernels, threads)
INDEX_16T=data/sift/profile-m16-efc200.vsidx  # 16 build threads (prefetch, profile, int8, deletes)
INDEX_100K=data/clustered100k/m16-efc200.vsidx
GTEST_SRC="$PWD/build/_deps/googletest-src"   # the sanitizer builds reuse setup_wsl.sh's copy: no second download

linux_load() { awk -v n="$(nproc)" '{ printf "%.0f", 100 * $1 / n }' /proc/loadavg; }
windows_load() {
  local ps=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
  if [[ -x $ps ]]; then
    "$ps" -NoProfile -Command '(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average' \
      2> /dev/null | tr -d '\r\n' || echo "-"
  else
    echo "-"
  fi
}
wait_for_quiet() {  # step name
  local tries=0 l w
  while :; do
    l=$(linux_load); w=$(windows_load)
    if [[ $w =~ ^[0-9]+(\.[0-9]+)?$ ]]; then w=$(printf '%.0f' "$w"); else w="-"; fi
    if { [[ $w == "-" ]] || ((w <= 20)); } && ((l <= 20)); then
      echo "$(date '+%F %T') $1: Linux ${l}%, Windows ${w}%" >> "$OUT/load.log"
      return
    fi
    if ((++tries >= 20)); then
      echo "$(date '+%F %T') $1: Linux ${l}%, Windows ${w}% (HIGH LOAD: ran anyway after 10 minutes)" >> "$OUT/load.log"
      return
    fi
    sleep 30
  done
}
sha_ok() { [[ -f $1 ]] && [[ $(sha256sum "$1" | cut -d' ' -f1) == "${SHA256[$1]}" ]]; }

step_environment() {
  local dir=$1
  if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
    echo "the clone has local changes: commit or discard them first" >&2
    git status --short >&2
    return 1
  fi
  {
    echo "date $(date '+%F %T %Z')"
    echo "commit $(git rev-parse HEAD)"
    echo "cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //'); $(nproc) logical CPUs"
    echo "memory $(free -g | awk '/^Mem:/ { print $2 }') GiB visible to Linux"
    echo "os $(. /etc/os-release && echo "$PRETTY_NAME"); kernel $(uname -r)"
    echo "$(g++ --version | head -1); $(cmake --version | head -1); $(perf --version 2> /dev/null || echo 'perf: none')"
    echo "build type $(grep -m1 '^CMAKE_BUILD_TYPE' build/CMakeCache.txt | cut -d= -f2)"
    "$PY" - << 'EOF'
import sys, importlib.metadata as md
names = ["numpy", "hnswlib", "faiss-cpu", "pybind11", "pytest", "matplotlib"]
print(f"python {sys.version.split()[0]}; " + "; ".join(f"{n} {md.version(n)}" for n in names))
EOF
  } > "$dir/environment.txt"
  cat "$dir/environment.txt"
}

step_data() {
  local dir=$1 f
  bash scripts/download_siftsmall.sh
  bash scripts/download_sift1m.sh
  [[ -f data/clustered100k/clustered100k_base.fvecs ]] ||
    "$PY" scripts/make_clustered.py 100000 data/clustered100k/clustered100k
  for f in "${!SHA256[@]}"; do
    if sha_ok "$f"; then echo "ok $f"; else echo "SHA-256 MISMATCH $f" >&2; return 1; fi
  done | sort | tee "$dir/sha256.txt"
}

step_tests() {
  local dir=$1
  cmake --build build > /dev/null
  ctest --test-dir build --output-on-failure > "$dir/ctest-avx2.txt" 2>&1
  VSEARCH_KERNEL=scalar ctest --test-dir build --output-on-failure > "$dir/ctest-scalar.txt" 2>&1
  "$PY" -m pytest -q -p no:cacheprovider > "$dir/pytest.txt" 2>&1
  "$PY" examples/demo.py > "$dir/demo.txt" 2>&1
  grep -h "tests passed" "$dir"/ctest-*.txt || true
  tail -1 "$dir/pytest.txt"
  tail -1 "$dir/demo.txt"
}

step_sanitizers() {
  local dir=$1
  local common=(-G Ninja -DVSEARCH_WERROR=ON -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$GTEST_SRC")
  export VSEARCH_SIFT1M_QUERIES=100  # the SIFT-1M brute-force sample, smaller under the sanitizers' slowdown
  cmake -S . -B build-tsan "${common[@]}" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVSEARCH_TSAN=ON > /dev/null
  cmake --build build-tsan > "$dir/tsan-build.txt" 2>&1
  TSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-tsan --output-on-failure > "$dir/tsan.txt" 2>&1
  cmake -S . -B build-v3 "${common[@]}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=x86-64-v3 > /dev/null
  cmake --build build-v3 > "$dir/v3-build.txt" 2>&1
  ctest --test-dir build-v3 --output-on-failure > "$dir/v3-avx2.txt" 2>&1
  VSEARCH_KERNEL=scalar ctest --test-dir build-v3 --output-on-failure > "$dir/v3-scalar.txt" 2>&1
  VSEARCH_WSL_CLONE="$PWD" bash scripts/test_python_asan.sh > "$dir/python-asan.txt" 2>&1
  unset VSEARCH_SIFT1M_QUERIES
  echo "ThreadSanitizer reports: $(grep -c 'WARNING: ThreadSanitizer' "$dir/tsan.txt" || true)"
  grep -h "tests passed" "$dir/tsan.txt" "$dir"/v3-*.txt || true
  grep -E "passed|failed" "$dir/python-asan.txt" | tail -2 || true
}

step_old_benches() {
  local dir=$1 c
  for c in "$OLD_KERNELS" "$OLD_PREFETCH"; do
    git worktree remove --force "build-old-$c/src" 2> /dev/null || true
    rm -rf "build-old-$c"
    git worktree add --detach "build-old-$c/src" "$c" > /dev/null 2>&1
    cmake -S "build-old-$c/src" -B "build-old-$c/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DVSEARCH_BUILD_TESTS=OFF -DVSEARCH_WERROR=OFF > /dev/null  # old code, newer compiler: warnings aren't news
    cmake --build "build-old-$c/build" --target vsearch_bench > "$dir/build-$c.txt" 2>&1
    echo "$c: $(git log -1 --format='%h %s' "$c")"
  done
}

step_indexes() {
  local dir=$1
  rm -f "$INDEX_1T" "$INDEX_16T" "$INDEX_100K"
  ./build/vsearch_bench --data data/sift/sift --index hnsw --ef 40,80,120 --repeats 1 --save-index "$INDEX_1T" \
    > "$dir/sift1m-1thread.txt"
  ./build/vsearch_bench --data data/sift/sift --index hnsw --ef 40,80,200 --repeats 1 --build-threads 16 \
    --save-index "$INDEX_16T" > "$dir/sift1m-16threads.txt"
  ./build/vsearch_bench --data data/clustered100k/clustered100k --index hnsw --ef 20,40,100 --repeats 1 \
    --build-threads 16 --save-index "$INDEX_100K" > "$dir/clustered100k-16threads.txt"
  grep -hiE "^build|recall" "$dir"/*.txt | head -20 || true
}

compare_step() {  # dir config plot-title-file
  local dir=$1 config=$2 run
  "$PY" bench/compare.py --config "$config" --out "$dir"
  run=$(find "$dir" -mindepth 1 -maxdepth 1 -type d | head -1)
  "$PY" bench/compare.py --equal-recall "$run" | tee "$dir/equal-recall.txt"
  "$PY" bench/plot.py "$run" --out "$dir/recall-qps.png"
}
step_compare_1thread() { compare_step "$1" bench/compare_sift1m.json; }
step_compare_16threads() { compare_step "$1" bench/compare_sift1m_16threads.json; }

step_prefetch_ab() {
  "$PY" scripts/prefetch_ab.py --old-bench "build-old-$OLD_PREFETCH/build/vsearch_bench" --lines 0,1,8 --out "$1"
}
step_profile() { bash bench/profile_search.sh "$1"; cat "$1/counters.txt"; }
step_profile_libraries() { "$PY" bench/profile_libraries.py --out "$1"; }
step_kernels() { "$PY" scripts/kernel_ab.py --old-bench "build-old-$OLD_KERNELS/build/vsearch_bench" --out "$1"; }
step_quantization_study() { "$PY" bench/quantization_study.py --out "$1"; }
step_quantization_graph() { "$PY" scripts/quantization_ab.py --out "$1"; }
step_quantization_1thread() {
  "$PY" scripts/quantization_ab.py --configs siftsmall,c100k,sift1m --variants float,r0,r20,drop --threads 1 --out "$1"
}
step_quantization_16threads() {
  "$PY" scripts/quantization_ab.py --configs c100k,sift1m --variants float,r0,r20,drop --threads 16 --out "$1"
}
step_deletes() {
  local share
  for share in 0.1 0.3; do
    taskset -c 2 "$PY" bench/delete_study.py --share "$share" --efs 20,30,40,60,80,120,200 --out "$1/share-$share"
  done
}
step_threads() { "$PY" scripts/thread_scaling.py --load-index "$INDEX_1T" --out "$1"; }
step_sift1m_detail() { "$PY" scripts/run_results.py --only sift1m_brute,sift1m_hnsw --runs 3 --out "$1"; }
step_build_threads() { "$PY" scripts/build_scaling.py --out "$1"; }

step_privacy() {
  local dir=$1
  if grep -rIl --exclude-dir=privacy -e "$HOME" -e "/home/" "$OUT" > "$dir/files.txt"; then
    echo "home directory paths found in:" >&2
    cat "$dir/files.txt" >&2
    return 1
  fi
  echo "no home directory paths in $OUT"
}

mkdir -p "$OUT"
echo "reproduce_all: $(git rev-parse --short HEAD) into $OUT, started $(date '+%F %T')"
for s in "${STEPS[@]}"; do
  IFS='|' read -r name timed what <<< "$s"
  [[ -z $ONLY || ",$ONLY," == *",$name,"* ]] || continue
  dir="$OUT/$name"
  if [[ -f $dir/.done ]]; then
    echo "== $name: done already"
    continue
  fi
  rm -rf "$dir"
  mkdir -p "$dir"
  ((timed)) && wait_for_quiet "$name"
  echo "== $name: $what ($(date '+%T'))"
  start=$SECONDS
  "step_${name//-/_}" "$dir" 2>&1 | tee "$dir/log.txt"
  # Results get published: write the clone's path as "." and the home directory as "~" in every text file.
  grep -rIl -e "$PWD" -e "$HOME" "$dir" | xargs -r sed -i -e "s|$PWD|.|g" -e "s|$HOME|~|g" || true
  echo "$((SECONDS - start)) s" > "$dir/.done"
  echo "== $name: finished in $((SECONDS - start)) s"
done
echo "reproduce_all: finished $(date '+%F %T')"
