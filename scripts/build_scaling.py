"""Build time against the number of build threads (gate B6, ADR 0025).

    python scripts/build_scaling.py [--data data/sift/sift] [--threads 1,4,8,16] [--ef 40,80,200] [--runs 3]
                                    [--search-threads 8] [--out DIR]

Each run is its own process that builds the index with add_many on N threads (M 16, efConstruction 200), checks
it (the bench stops on a broken graph) and measures recall. Runs are interleaved, thread counts in turn, rotating
which goes first; not pinned (the threads need the cores). A parallel build isn't bit-identical to a serial one
(linking order depends on timing), so recall and the checker's unreachable-node counts are reported per run, not
required to match. Searches run on --search-threads threads only to keep runs short: QPS here is not the point.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_results import cpu_load, parse  # noqa: E402


def unreachable(text):
    """Total nodes the checker found unreachable from the entry point, over all layers."""
    m = re.search(r"unreachable from the entry point, per layer:((?: L\d+ \d+)+)", text)
    return sum(int(x) for x in re.findall(r"L\d+ (\d+)", m.group(1))) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/sift/sift")
    ap.add_argument("--threads", default="1,4,8,16")
    ap.add_argument("--ef", default="40,80,200")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--bench", default=os.path.join("build", "vsearch_bench"))
    ap.add_argument("--out", default=os.path.join("results", f"build-threads-{date.today():%Y%m%d}"))
    a = ap.parse_args()
    counts = [int(t) for t in a.threads.split(",")]
    os.makedirs(a.out, exist_ok=True)

    results = {t: [] for t in counts}
    loads = []
    for run in range(a.runs):
        order = counts[run % len(counts):] + counts[:run % len(counts)]
        for t in order:
            load = cpu_load()
            loads.append(load)
            cmd = [a.bench, "--data", a.data, "--index", "hnsw", "--m", "16", "--efc", "200", "--ef", a.ef,
                   "--repeats", "1", "--threads", str(a.search_threads), "--build-threads", str(t)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            name = f"build{t}_run{run + 1}.txt"
            with open(os.path.join(a.out, name), "w", encoding="utf-8", newline="\n") as f:
                f.write(f"$ {' '.join(cmd)}\n# CPU load before: {load}\n" + proc.stdout + proc.stderr)
            if proc.returncode != 0:
                sys.exit(f"{name}: exit {proc.returncode}\n{proc.stderr}")
            r = parse(proc.stdout)
            r["unreachable"] = unreachable(proc.stdout)
            results[t].append(r)
            print(f"run {run + 1} build threads {t:2d}: {r['build_s']:.1f} s, unreachable {r['unreachable']}, "
                  + "  ".join(f"ef {ef} recall {row['recall']:.4f}" for ef, row in r["rows"].items()), flush=True)

    efs = list(results[counts[0]][0]["rows"].keys())
    base = statistics.median(r["build_s"] for r in results[counts[0]])
    known = [x for x in loads if x is not None]
    lines = [f"# Build time by thread count ({date.today():%d %b %Y})", "",
             f"`{os.path.basename(a.data)}`, M 16, efConstruction 200, add_many; {a.runs} builds per thread count, "
             "interleaved, not pinned.",
             "Environment: " + re.sub(r"searches run on \d+ threads?; ", "", results[counts[0]][0]["env"]),
             f"CPU load before runs: {min(known):.0f}–{max(known):.0f}%" if known else "", "",
             "| build threads | build s, median (min–max) | speed-up vs 1 | per thread | unreachable nodes | "
             + " | ".join(f"recall ef {ef}" for ef in efs) + " |",
             "|---:|---:|---:|---:|---:|" + "---:|" * len(efs)]
    for t in counts:
        runs = results[t]
        secs = [r["build_s"] for r in runs]
        med, lo, hi = statistics.median(secs), min(secs), max(secs)
        text = f"{med:.1f} ({lo:.1f}–{hi:.1f}; range {100 * (hi - lo) / med:.0f}%)"
        unr = "/".join(str(r["unreachable"]) for r in runs)
        recalls = " | ".join(
            "/".join(f"{r['rows'][ef]['recall']:.4f}" for r in runs) for ef in efs)
        lines.append(f"| {t} | {text} | {base / med:.2f}× | {base / med / t:.0%} | {unr} | {recalls} |")
    lines += ["", "Unreachable nodes and recall: one value per build, in run order."]
    with open(os.path.join(a.out, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
