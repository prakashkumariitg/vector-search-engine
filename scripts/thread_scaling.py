"""Search throughput against the number of threads (gate B6, ADR 0024).

    python scripts/thread_scaling.py --load-index data/sift/sift-m16-efc200.vsidx [--data data/sift/sift]
                                     [--threads 1,2,4,8,16] [--ef 40,80,200] [--runs 3] [--out DIR]

Each run is its own process that loads a saved index (build one with vsearch_bench --save-index) and times
search_many over every query at each efSearch. Runs are interleaved, thread counts in turn, rotating which goes
first. Not pinned: the threads need the cores. Recall and distances per query must be identical for every thread
count (search_many returns exactly what search returns), and the script fails if they aren't. Speed-ups are
ratios of medians measured in the same session; the raw outputs and a summary go to --out.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_results import cpu_load, parse, spread  # noqa: E402


def latencies(text):
    """{ef: (p50, p99)} from the bench's latency lines (single-thread, each query timed alone)."""
    return {ef: (float(p50), float(p99)) for ef, p50, p99 in
            re.findall(r"^latency\s+ef (\d+): p50 ([\d.]+) us, p99 ([\d.]+) us", text, re.M)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--load-index", required=True)
    ap.add_argument("--data", default="data/sift/sift")
    ap.add_argument("--threads", default="1,2,4,8,16")
    ap.add_argument("--ef", default="40,80,200")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--bench", default=os.path.join("build", "vsearch_bench"))
    ap.add_argument("--out", default=os.path.join("results", f"threads-{date.today():%Y%m%d}"))
    a = ap.parse_args()
    counts = [int(t) for t in a.threads.split(",")]
    os.makedirs(a.out, exist_ok=True)

    results = {t: [] for t in counts}  # thread count -> parsed runs
    loads = []
    for run in range(a.runs):
        order = counts[run % len(counts):] + counts[:run % len(counts)]  # rotate who goes first
        for t in order:
            load = cpu_load()
            loads.append(load)
            cmd = [a.bench, "--data", a.data, "--index", "hnsw", "--load-index", a.load_index, "--ef", a.ef,
                   "--repeats", str(a.repeats), "--threads", str(t)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            name = f"threads{t}_run{run + 1}.txt"
            with open(os.path.join(a.out, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(f"$ {' '.join(cmd)}\n# CPU load before: {load}\n" + proc.stdout + proc.stderr)
            if proc.returncode != 0:
                sys.exit(f"{name}: exit {proc.returncode}\n{proc.stderr}")
            r = parse(proc.stdout)
            r["latency"] = latencies(proc.stdout)
            results[t].append(r)
            print(f"run {run + 1} threads {t:2d}: " + "  ".join(
                f"ef {ef} {row['qps']:,.0f} QPS" for ef, row in r["rows"].items()), flush=True)

    # Same answers whatever the thread count: identical recall and distance counts in every run.
    ref = results[counts[0]][0]["rows"]
    for t in counts:
        for r in results[t]:
            for ef, row in r["rows"].items():
                if (row["recall"], row["dist"]) != (ref[ef]["recall"], ref[ef]["dist"]):
                    sys.exit(f"threads {t} ef {ef}: recall/dist {row['recall']}/{row['dist']} differ from "
                             f"{ref[ef]['recall']}/{ref[ef]['dist']}")

    efs = list(ref.keys())
    lines = [f"# Search throughput by thread count ({date.today():%d %b %Y})", "",
             f"`{os.path.basename(a.data)}`, saved index `{os.path.basename(a.load_index)}`; {a.runs} runs per "
             f"thread count, interleaved, not pinned; {a.repeats} timed batches per efSearch, median batch.",
             "Environment: " + re.sub(r"searches run on \d+ threads?; ", "", results[counts[0]][0]["env"]),
             f"CPU load before runs: {min(x for x in loads if x is not None):.0f}–"
             f"{max(x for x in loads if x is not None):.0f}%" if any(x is not None for x in loads) else "",
             "", "Recall and distances per query: identical for every thread count and run (checked).", ""]
    for ef in efs:
        base = statistics.median(r["rows"][ef]["qps"] for r in results[counts[0]])
        lines += [f"## efSearch {ef} (recall@10 {ref[ef]['recall']:.4f}, {ref[ef]['dist']:,.1f} distances/query)", "",
                  "| threads | QPS, median (min–max) | speed-up vs 1 thread | per thread |", "|---:|---:|---:|---:|"]
        for t in counts:
            med, text = spread([r["rows"][ef]["qps"] for r in results[t]])
            lines.append(f"| {t} | {text} | {med / base:.2f}× | {med / base / t:.0%} |")
        lat = [r["latency"].get(ef) for r in results[counts[0]] if r["latency"].get(ef)]
        if lat:
            lines += ["", f"Latency, one thread, each query timed alone (median of runs): p50 "
                      f"{statistics.median(x[0] for x in lat):.1f} us, p99 {statistics.median(x[1] for x in lat):.1f} us.",
                      ""]
    with open(os.path.join(a.out, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
