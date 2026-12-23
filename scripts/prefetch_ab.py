#!/usr/bin/env python3
"""Software prefetching in search: how many cache lines per vector, timed the same way (ADR 0028).

    python scripts/prefetch_ab.py [--old-bench PATH] [--lines 0,1,2,4,8] [--runs 3] [--cpu 2] [--out DIR]

Variants: "pN", the current bench with --prefetch N (N = 0 is the new two-pass loop with prefetching off); "old",
optional, a bench built at the commit before the change (the one-pass loop), so old -> p0 is the cost of the two
passes alone. Every run is a separate process pinned to one CPU; runs are interleaved and the variant order rotates.
Prefetching never changes the work: recall and distances per query must match across variants, or the script stops.
Needs data/siftsmall, data/sift and an index saved with
`vsearch_bench --data data/sift/sift --index hnsw --build-threads 16 --save-index data/sift/profile-m16-efc200.vsidx`.
"""
import argparse
import datetime
import pathlib
import statistics
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_results import cpu_load, parse, pinned  # noqa: E402  (same pinning and parsing as the README results)

SIFT = "data/siftsmall/siftsmall"
SIFT1M = "data/sift/sift"
INDEX_1M = "data/sift/profile-m16-efc200.vsidx"
CONFIGS = [  # name, bench arguments
    ("siftsmall HNSW", ["--data", SIFT, "--index", "hnsw", "--m", "16", "--efc", "200", "--ef", "20,80",
                        "--repeats", "101"]),
    ("SIFT-1M HNSW (loaded)", ["--data", SIFT1M, "--index", "hnsw", "--m", "16", "--efc", "200",
                               "--ef", "40,80,200", "--repeats", "3", "--load-index", INDEX_1M]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-bench", help="bench built before the change: adds the 'old' variant")
    ap.add_argument("--bench", default="build/vsearch_bench")
    ap.add_argument("--lines", default="0,1,2,4,8")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--out", default="results/prefetch")
    args = ap.parse_args()
    variants = ([] if args.old_bench is None else ["old"]) + [f"p{n}" for n in args.lines.split(",")]
    out = pathlib.Path(args.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)

    def command(variant, bench_args):
        if variant == "old":
            return [args.old_bench] + bench_args
        return [args.bench] + bench_args + ["--prefetch", variant[1:]]

    results = {}  # (config, variant) -> list of parsed runs
    for run in range(args.runs):
        shift = run % len(variants)
        order = variants[shift:] + variants[:shift]
        for name, bench_args in CONFIGS:
            for variant in order:
                load = cpu_load()
                text = subprocess.run(pinned(command(variant, bench_args), args.cpu), capture_output=True, text=True,
                                      check=True).stdout
                (out / f"{name.replace(' ', '_')}-{variant}-{run}.txt").write_text(text, encoding="utf-8")
                r = parse(text)
                r["load"] = load
                results.setdefault((name, variant), []).append(r)
                print(f"run {run + 1}/{args.runs}  {name:24} {variant:4}  load {load}%", flush=True)

    base = "p0"
    print(f"\n{out}\nmedian QPS over {args.runs} runs (min-max); ratios are to {base} (prefetch off), of medians\n")
    print("| configuration | row | recall | dist/query | " + " | ".join(variants) + " | " +
          " | ".join(f"{v} ÷ {base}" for v in variants if v != base) + " |")
    print("|---|---|---:|---:|" + "---:|" * (2 * len(variants) - 1))
    for name, _ in CONFIGS:
        rows = results[(name, base)][0]["rows"]
        for row in rows:
            med = {}
            for v in variants:
                runs = results[(name, v)]
                for r in runs:  # the same work in every variant and run
                    a, b = r["rows"][row], rows[row]
                    if (a["recall"], a["dist"]) != (b["recall"], b["dist"]):
                        sys.exit(f"{name} {row}: {v} gives recall/dist {a['recall']}/{a['dist']}, "
                                 f"{base} {b['recall']}/{b['dist']}: not the same work")
                qps = [r["rows"][row]["qps"] for r in runs]
                med[v] = (statistics.median(qps), min(qps), max(qps))
            cells = [f"{m:,.0f} ({lo:,.0f}–{hi:,.0f})" for m, lo, hi in med.values()]
            ratios = [f"{med[v][0] / med[base][0]:.2f}×" for v in variants if v != base]
            print(f"| {name} | ef {row} | {rows[row]['recall']:.4f} | {rows[row]['dist']} | " + " | ".join(cells) +
                  " | " + " | ".join(ratios) + " |")
    loads = [r["load"] for rs in results.values() for r in rs if r["load"] is not None]
    if loads:
        print(f"\nCPU load at run starts: {min(loads):.0f}–{max(loads):.0f}%")


if __name__ == "__main__":
    main()
