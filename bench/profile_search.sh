#!/usr/bin/env bash
# Profiles HNSW search on SIFT-1M with perf (ADR 0027). Linux / WSL2; run from the repo root after the release build.
#
#   bash bench/profile_search.sh [OUT]          # default OUT: docs/results/profile-sift1m-YYYYMMDD
#
# Needs perf (Ubuntu: sudo apt-get install linux-tools-generic) and SIFT-1M (scripts/download_sift1m.sh). No root:
# counters and samples are user space only, which works at the default perf_event_paranoid = 2.
#  1. Counters per query, from the release build pinned to one CPU: each event group runs twice, 11 and 1 search
#     passes over a saved index, and the difference is divided by 10 x 10,000 queries (loading cancels out).
#     SIFT-small too (fits in L3), for comparison.
#  2. Samples with call stacks from a second build with frame pointers (build-prof): where time goes, the hot
#     instructions of the distance function, and a flamegraph.
set -euo pipefail

OUT="${1:-docs/results/profile-sift1m-$(date +%Y%m%d)}"
CPU="${VSEARCH_PROFILE_CPU:-2}"
INDEX=data/sift/profile-m16-efc200.vsidx
ARGS=(--index hnsw --m 16 --efc 200 --ef 80)
# VSEARCH_PROFILE_PREFETCH=N profiles with search prefetching N lines per vector (ADR 0028); unset: the default.
[[ -n "${VSEARCH_PROFILE_PREFETCH:-}" ]] && ARGS+=(--prefetch "$VSEARCH_PROFILE_PREFETCH")
mkdir -p "$OUT/counters"
command -v perf > /dev/null || { echo "perf not found: sudo apt-get install linux-tools-generic" >&2; exit 1; }
[[ -f data/sift/sift_base.fvecs ]] || { echo "SIFT-1M missing: bash scripts/download_sift1m.sh" >&2; exit 1; }

cmake --build build --target vsearch_bench > /dev/null
cmake -S . -B build-prof -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-fno-omit-frame-pointer -g" > /dev/null
cmake --build build-prof --target vsearch_bench > /dev/null
[[ -f $INDEX ]] || ./build/vsearch_bench --data data/sift/sift "${ARGS[@]}" --repeats 1 --build-threads 16 \
  --save-index "$INDEX" > /dev/null

# Zen 3 core counters: six per group, so nothing is multiplexed. ls_dmnd_fills_from_sys.mem_io_local: lines the
# program waited for that came from RAM; ls_hw_pf / ls_sw_pf: lines brought from RAM by the hardware / software
# prefetcher. Other CPUs: replace the second group.
G1=cycles:u,instructions:u,L1-dcache-loads:u,L1-dcache-load-misses:u,l2_cache_req_stat.ls_rd_blk_c:u,ls_dmnd_fills_from_sys.mem_io_local:u
G2=cycles:u,ls_dmnd_fills_from_sys.lcl_l2:u,ls_dmnd_fills_from_sys.int_cache:u,ls_hw_pf_dc_fills.mem_io_local:u,ls_sw_pf_dc_fills.mem_io_local:u,ex_ret_instr:u
count() {  # name events passes bench-args...
  local name=$1 events=$2 passes=$3; shift 3
  taskset -c "$CPU" perf stat -x, -e "$events" -o "$OUT/counters/$name.csv" -- ./build/vsearch_bench "$@" \
    --repeats "$passes" > "$OUT/counters/$name.txt" 2>&1
}
for g in 1 2; do
  eval "events=\$G$g"
  count "sift1m-g$g-a" "$events" 11 --data data/sift/sift "${ARGS[@]}" --load-index "$INDEX"
  count "sift1m-g$g-b" "$events" 1 --data data/sift/sift "${ARGS[@]}" --load-index "$INDEX"
done
mkdir -p "$OUT/counters-small"
for g in 1 2; do
  eval "events=\$G$g"
  # SIFT-small builds in each run (serial, fixed seed: the same graph); 1,000 extra passes x 100 queries.
  count "small-g$g-a" "$events" 1001 --data data/siftsmall/siftsmall "${ARGS[@]}"
  count "small-g$g-b" "$events" 1 --data data/siftsmall/siftsmall "${ARGS[@]}"
done
mv "$OUT"/counters/small-* "$OUT/counters-small/"
{
  python3 bench/profile_summary.py counters "$OUT/counters" 100000
  python3 bench/profile_summary.py counters "$OUT/counters-small" 100000
} > "$OUT/counters.txt"

# Samples: 10 passes from the saved index, call stacks through frame pointers (--user-callchains: no root needed).
# perf.data goes in build-prof: perf record cannot write to a Windows drive (/mnt/c) from WSL.
DATA=build-prof/perf.data
taskset -c "$CPU" perf record -q -F 4999 --call-graph fp --user-callchains -e cycles:u -o "$DATA" -- \
  ./build-prof/vsearch_bench --data data/sift/sift "${ARGS[@]}" --repeats 10 --load-index "$INDEX" > "$OUT/record.txt"
FG="${FLAMEGRAPH_DIR:-build-prof/FlameGraph}"
[[ -d $FG ]] || git clone -q --depth 1 https://github.com/brendangregg/FlameGraph.git "$FG"
perf script -i "$DATA" 2> /dev/null | "$FG/stackcollapse-perf.pl" > "$OUT/stacks.folded"
python3 bench/profile_summary.py stacks "$OUT/stacks.folded" HnswIndex::search > "$OUT/where-time-goes.txt"
grep "HnswIndex::search" "$OUT/stacks.folded" | sed 's/^.*\(vsearch::HnswIndex::search\)/\1/' |
  "$FG/flamegraph.pl" --title "vsearch HNSW search, SIFT-1M, efSearch 80, one thread (perf, cycles)" \
    --width 1400 --colors java > "$OUT/flamegraph.svg"
perf annotate -i "$DATA" --stdio --no-source \
  "vsearch::detail::l2_squared_avx2(float const*, float const*, unsigned long)" 2> /dev/null |
  grep -E "^ +[0-9]+\.[0-9]+ :" > "$OUT/distance-annotated.txt"
rm "$DATA"  # large and machine-specific; the folded stacks keep what the summaries need

{
  echo "commit $(git rev-parse --short HEAD)"
  echo "cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
  echo "os $(. /etc/os-release && echo "$PRETTY_NAME"); kernel $(uname -r)"
  echo "$(perf --version); $(g++ --version | head -1)"
  echo "pinned to CPU $CPU; efSearch 80; M 16; efConstruction 200; prefetch ${VSEARCH_PROFILE_PREFETCH:-default}"
} > "$OUT/environment.txt"
cat "$OUT/counters.txt" "$OUT/where-time-goes.txt"
echo "results in $OUT"
