"""Summaries for bench/profile_search.sh (ADR 0027): per-query hardware counters, and where search time goes.

    python bench/profile_summary.py counters OUT QUERIES   # OUT/*-a.csv minus OUT/*-b.csv, per query
    python bench/profile_summary.py stacks FOLDED MARKER   # self time inside frames named MARKER, and over all
                                                           # samples except loading (stacks can be incomplete)

Counters are measured by subtraction: run A does `extra` more search passes than run B, with everything else
(loading the index, reading the queries, the latency pass) the same, so (A - B) / (extra passes x queries) is the
cost of one query alone.
"""

import collections
import csv
import pathlib
import sys


def read_perf_csv(path):
    """`perf stat -x,` output -> {event: count}. Comment lines and events perf could not count are skipped;
    the ':u' (user space only) suffix is dropped."""
    counts = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 3 or row[0].startswith("#"):
                continue
            try:
                value = float(row[0])
            except ValueError:  # "<not counted>", "<not supported>"
                continue
            counts[row[2].removesuffix(":u")] = value
    return counts


def per_query(a, b, queries):
    """(A - B) / queries for every event in both runs."""
    if queries <= 0:
        raise ValueError("queries must be positive")
    return {event: (a[event] - b[event]) / queries for event in a if event in b}


def derived(per):
    """The ratios worth reading first: IPC (below 1: mostly waiting), L1 miss rate, lines from RAM."""
    out = {}
    if per.get("cycles") and "instructions" in per:
        out["IPC"] = per["instructions"] / per["cycles"]
    if per.get("L1-dcache-loads") and "L1-dcache-load-misses" in per:
        out["L1 miss rate"] = per["L1-dcache-load-misses"] / per["L1-dcache-loads"]
    return out


def leaf_shares(folded_lines, marker):
    """Self time per function, as a share of the samples whose stack contains a frame with `marker` in its name.
    folded_lines: 'frame;frame;leaf count' lines (stackcollapse-perf.pl). Inlined intrinsics (_mm*) are charged to
    the function they were inlined into, so an AVX loop shows up as its function, not as twenty _mm256_* rows.
    Returns (share of all samples inside marker, [(function, share), ...] largest first)."""
    total = inside = 0
    self_time = collections.Counter()
    for line in folded_lines:
        line = line.strip()
        if not line:
            continue
        stack, count = line.rsplit(" ", 1)
        count = int(count)
        total += count
        frames = stack.split(";")
        if not any(marker in f for f in frames):
            continue
        inside += count
        while len(frames) > 1 and frames[-1].startswith("_mm"):
            frames.pop()
        self_time[frames[-1]] += count
    if inside == 0:
        return 0.0, []
    return inside / total, [(name, n / inside) for name, n in self_time.most_common()]


# Frames of the index-loading phase (reading the file, checking the graph): not search.
LOADING = ("HnswIndex::load", "check_graph", "fnv1a", "unreachable")


def leaf_shares_all(folded_lines, exclude=LOADING):
    """Self time per function over every sample whose stack has no frame from `exclude`: needs only the sampled
    instruction, not a complete call stack. Frame-pointer stacks break for some samples (in the prefetching profile
    about a quarter of the distance samples had stacks ending at _start), so this is the summary to trust; intrinsics
    are charged to their function as in leaf_shares. Returns [(function, share), ...] largest first."""
    total = 0
    self_time = collections.Counter()
    for line in folded_lines:
        line = line.strip()
        if not line:
            continue
        stack, count = line.rsplit(" ", 1)
        frames = stack.split(";")
        if any(any(x in f for x in exclude) for f in frames):
            continue
        while len(frames) > 1 and frames[-1].startswith("_mm"):
            frames.pop()
        self_time[frames[-1]] += int(count)
        total += int(count)
    return [] if total == 0 else [(name, n / total) for name, n in self_time.most_common()]


def main(argv):
    if len(argv) == 4 and argv[1] == "counters":
        out, queries = pathlib.Path(argv[2]), int(argv[3])
        for a_path in sorted(out.glob("*-a.csv")):
            name = a_path.name.removesuffix("-a.csv")
            per = per_query(read_perf_csv(a_path), read_perf_csv(out / f"{name}-b.csv"), queries)
            print(f"{name}: per query")
            for event, value in per.items():
                print(f"  {event:42s} {value:12,.0f}")
            for key, value in derived(per).items():
                print(f"  {key:42s} {value:12.2f}" if key == "IPC" else f"  {key:42s} {value:12.1%}")
        return 0
    if len(argv) == 4 and argv[1] == "stacks":
        with open(argv[2], encoding="utf-8", errors="replace") as f:
            share, rows = leaf_shares(f, argv[3])
        print(f"samples inside {argv[3]}: {share:.1%} of all; self time inside it:")
        for name, s in rows[:15]:
            print(f"  {s:6.1%}  {name[:140]}")
        with open(argv[2], encoding="utf-8", errors="replace") as f:
            rows = leaf_shares_all(f)
        print("self time over all samples except loading the index (needs no complete stack; trust this one):")
        for name, s in rows[:15]:
            print(f"  {s:6.1%}  {name[:140]}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
