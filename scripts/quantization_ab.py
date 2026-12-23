#!/usr/bin/env python3
"""HNSW search on int8 codes: recall, speed and memory against float32, timed the same way (ADR 0031).

    python scripts/quantization_ab.py [--configs siftsmall,c100k,sift1m] [--variants float,r0,r20,r1000,drop]
                                      [--threads 1] [--runs 3] [--cpu 2] [--out DIR]

Variants: "float", the index as built; "rN", the same index after --quantize with --rerank N (r0: code distances
only; a large N re-ranks the whole beam); "drop", codes only with the float32 vectors freed (ADR 0032). Every run is
a separate process; with one search thread it is pinned to one CPU, with more it isn't pinned. Runs are interleaved
and the variant order rotates (ADR 0017). Unlike prefetching, quantization changes the answers, so recall is reported
per variant (it is deterministic: the script stops if it differs between runs of one variant).
Configurations: siftsmall (10k: floats and codes both fit in L3); c100k (100k clustered: only the codes fit in a 16 MB
L3; `python scripts/make_clustered.py 100000 data/clustered100k/clustered100k`, then save an index with
`vsearch_bench --data data/clustered100k/clustered100k --index hnsw --build-threads 16 --save-index INDEX_100K`);
sift1m (neither fits; the saved index of scripts/prefetch_ab.py).
"""
import argparse
import datetime
import pathlib
import re
import statistics
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from prefetch_ab import CONFIGS as PREFETCH_CONFIGS  # noqa: E402  (siftsmall and SIFT-1M, as the prefetch A/B)
from run_results import cpu_load, parse, pinned  # noqa: E402

C100K = "data/clustered100k/clustered100k"
INDEX_100K = "data/clustered100k/m16-efc200.vsidx"
CONFIGS = {
    "siftsmall": PREFETCH_CONFIGS[0],
    "c100k": ("clustered 100k HNSW (loaded)", ["--data", C100K, "--index", "hnsw", "--m", "16", "--efc", "200",
                                               "--ef", "20,40,100", "--repeats", "101", "--load-index", INDEX_100K]),
    "sift1m": PREFETCH_CONFIGS[1],
}


def variant_args(variant):
    if variant == "float":
        return []
    if variant == "drop":
        return ["--quantize", "--drop-floats"]
    return ["--quantize", "--rerank", variant[1:]]


def code_bytes(text):
    m = re.search(r"^codes\s+([\d.]+) MiB", text, re.M)
    return float(m.group(1)) if m else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="build/vsearch_bench")
    ap.add_argument("--configs", default="siftsmall,sift1m")
    ap.add_argument("--variants", default="float,r0,r20,r1000")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--out", default="results/quantization")
    args = ap.parse_args()
    variants = args.variants.split(",")
    if variants[0] != "float":
        sys.exit("--variants must start with float (the baseline)")
    configs = [CONFIGS[c] for c in args.configs.split(",")]
    out = pathlib.Path(args.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)

    def command(variant, bench_args):
        threads = [] if args.threads == 1 else ["--threads", str(args.threads)]
        cmd = [args.bench] + bench_args + variant_args(variant) + threads
        return pinned(cmd, args.cpu) if args.threads == 1 else cmd

    results, memory = {}, {}
    for run in range(args.runs):
        shift = run % len(variants)
        order = variants[shift:] + variants[:shift]
        for name, bench_args in configs:
            for variant in order:
                load = cpu_load()
                text = subprocess.run(command(variant, bench_args), capture_output=True, text=True, check=True).stdout
                (out / f"{name.replace(' ', '_')}-{variant}-{run}.txt").write_text(text, encoding="utf-8")
                r = parse(text)
                r["load"] = load
                results.setdefault((name, variant), []).append(r)
                memory[(name, variant)] = (r["mib"], code_bytes(text))
                print(f"run {run + 1}/{args.runs}  {name:24} {variant:6}  load {load}%", flush=True)

    base = "float"
    pinning = "pinned to one CPU" if args.threads == 1 else "not pinned"
    lines = [f"{args.threads} search thread(s), {pinning}; median QPS over {args.runs} runs (min-max); "
             "ratios are to float32, of medians", "",
             "| configuration | row | " + " | ".join(f"recall {v}" for v in variants) + " | " +
             " | ".join(f"QPS {v}" for v in variants) + " | " + " | ".join(f"{v} ÷ float" for v in variants[1:]) +
             " |", "|---|---|" + "---:|" * (3 * len(variants) - 1)]
    for name, _ in configs:
        for row in results[(name, base)][0]["rows"]:
            recall, med = {}, {}
            for v in variants:
                runs = results[(name, v)]
                if len({(r["rows"][row]["recall"], r["rows"][row]["dist"]) for r in runs}) != 1:
                    sys.exit(f"{name} {row} {v}: recall or distances differ between runs")
                recall[v] = runs[0]["rows"][row]["recall"]
                qps = [r["rows"][row]["qps"] for r in runs]
                med[v] = (statistics.median(qps), min(qps), max(qps))
            lines.append(f"| {name} | ef {row} | " + " | ".join(f"{recall[v]:.4f}" for v in variants) + " | " +
                         " | ".join(f"{m:,.0f} ({lo:,.0f}–{hi:,.0f})" for m, lo, hi in med.values()) + " | " +
                         " | ".join(f"{med[v][0] / med[base][0]:.2f}×" for v in variants[1:]) + " |")
    lines += ["", "| configuration | variant | index memory (MiB) | of which int8 codes (MiB) |", "|---|---|---:|---:|"]
    for (name, v), (total, codes) in memory.items():
        lines.append(f"| {name} | {v} | {total} | {codes} |")
    loads = [r["load"] for rs in results.values() for r in rs if r["load"] is not None]
    if loads:
        lines.append(f"\nCPU load at run starts: {min(loads):.0f}–{max(loads):.0f}%")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{out}\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
