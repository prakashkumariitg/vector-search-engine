#!/usr/bin/env python3
"""Where the AVX2 speed comes from: three distance kernels, timed the same way (ADR 0023).

    python scripts/kernel_ab.py --old-bench PATH [--runs 3] [--cpu 2] [--out results/kernels] [--skip-1m]

Variants: "old", the one-accumulator loop, from a bench built at the commit before the kernels (pass its path);
"scalar", the new 32-lane kernel (--kernel scalar); "avx2" (--kernel avx2). old -> scalar is the gain from
independent accumulators (which the compiler can also vectorise with baseline SSE); scalar -> avx2 is the gain from
8-wide AVX2 instructions. Every run is a separate process pinned to one CPU; runs are interleaved and the variant
order rotates (old scalar avx2, scalar avx2 old, ...). SIFT distances are whole numbers, so all three kernels give
identical distances: recall and distances per query must match exactly across variants, or the script stops.
The new variants search with --prefetch 0 (the one-pass loop, as the old bench has): since prefetching became the
default (ADR 0028), leaving it on would credit its 1.3-1.4x on SIFT-1M to the kernels (found at B-final).
Needs data/siftsmall and, unless --skip-1m, data/sift with the index saved by
`vsearch_bench --data data/sift/sift --index hnsw --save-index data/sift/sift-m16-efc200.vsidx`.
"""
import argparse
import datetime
import os
import pathlib
import statistics
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_results import cpu_load, parse, pinned  # noqa: E402  (same pinning and parsing as the README results)

SIFT = "data/siftsmall/siftsmall"
SIFT1M = "data/sift/sift"
INDEX_1M = "data/sift/sift-m16-efc200.vsidx"
CONFIGS = [  # name, bench arguments
    ("siftsmall brute force", ["--data", SIFT, "--index", "brute", "--repeats", "5"]),
    ("siftsmall HNSW", ["--data", SIFT, "--index", "hnsw", "--m", "16", "--efc", "200", "--ef", "20,40",
                        "--repeats", "101"]),
    ("SIFT-1M HNSW (loaded)", ["--data", SIFT1M, "--index", "hnsw", "--m", "16", "--efc", "200",
                               "--ef", "40,80,120", "--repeats", "5", "--load-index", INDEX_1M]),
]
VARIANTS = ["old", "scalar", "avx2"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-bench", required=True)
    ap.add_argument("--bench", default="build/vsearch_bench")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--out", default="results/kernels")
    ap.add_argument("--skip-1m", action="store_true")
    args = ap.parse_args()
    configs = CONFIGS[:2] if args.skip_1m else CONFIGS
    out = pathlib.Path(args.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)

    def command(variant, bench_args):
        if variant == "old":
            return [args.old_bench] + bench_args
        prefetch_off = ["--prefetch", "0"] if "hnsw" in bench_args else []  # the bench refuses it for brute force
        return [args.bench] + bench_args + ["--kernel", variant] + prefetch_off

    results = {}  # (config, variant) -> list of parsed runs
    for run in range(args.runs):
        order = VARIANTS[run % 3:] + VARIANTS[:run % 3]
        for name, bench_args in configs:
            for variant in order:
                load = cpu_load()
                text = subprocess.run(pinned(command(variant, bench_args), args.cpu), capture_output=True, text=True,
                                      check=True).stdout
                (out / f"{name.replace(' ', '_')}-{variant}-{run}.txt").write_text(text, encoding="utf-8")
                r = parse(text)
                r["load"] = load
                results.setdefault((name, variant), []).append(r)
                print(f"run {run + 1}/{args.runs}  {name:24} {variant:6}  load {load}%", flush=True)

    print(f"\n{out}\nmedian QPS over {args.runs} runs (min-max); speed-ups are ratios of medians\n")
    print("| configuration | row | recall | dist/query | old | scalar | avx2 | scalar ÷ old | avx2 ÷ scalar | avx2 ÷ old |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, _ in configs:
        rows = results[(name, "avx2")][0]["rows"]
        for row in rows:
            med = {}
            for v in VARIANTS:
                runs = results[(name, v)]
                for r in runs:  # same work in every variant and run
                    a, b = r["rows"][row], rows[row]
                    if (a["recall"], a["dist"]) != (b["recall"], b["dist"]):
                        sys.exit(f"{name} {row}: {v} gives recall/dist {a['recall']}/{a['dist']}, "
                                 f"avx2 {b['recall']}/{b['dist']}: not the same work")
                qps = [r["rows"][row]["qps"] for r in runs]
                med[v] = (statistics.median(qps), min(qps), max(qps))
            cell = {v: f"{m:,.0f} ({lo:,.0f}–{hi:,.0f})" for v, (m, lo, hi) in med.items()}
            label = "exact" if row == "exact" else f"ef {row}"
            dist = rows[row]["dist"]
            print(f"| {name} | {label} | {rows[row]['recall']:.4f} | {dist if dist else '–'} | {cell['old']} | "
                  f"{cell['scalar']} | {cell['avx2']} | {med['scalar'][0] / med['old'][0]:.2f}× | "
                  f"{med['avx2'][0] / med['scalar'][0]:.2f}× | {med['avx2'][0] / med['old'][0]:.2f}× |")
        builds = {v: [r["build_s"] for r in results[(name, v)] if r["build_s"]] for v in VARIANTS}
        if "loaded" not in name and all(builds.values()):
            print(f"| {name} | build s | | | " + " | ".join(f"{statistics.median(builds[v]):.2f}" for v in VARIANTS)
                  + " | | | |")
    loads = [r["load"] for rs in results.values() for r in rs if r["load"] is not None]
    if loads:
        print(f"\nCPU load at run starts: {min(loads):.0f}–{max(loads):.0f}%")


if __name__ == "__main__":
    main()
