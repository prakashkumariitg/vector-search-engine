#!/usr/bin/env python3
"""HNSW search on int8 codes: recall, speed and memory against float32, timed the same way (ADR 0031).

    python scripts/quantization_ab.py [--rerank 0,20,1000] [--runs 3] [--cpu 2] [--out DIR]

Variants: "float", the index as built; "rN", the same index after --quantize with --rerank N (r0: code distances
only; a large N re-ranks the whole beam). Every run is a separate process pinned to one CPU; runs are interleaved and
the variant order rotates (ADR 0017). Unlike prefetching, quantization changes the answers, so recall is reported per
variant (it is deterministic: the script stops if it differs between runs of one variant). Needs data/siftsmall,
data/sift and the saved index of scripts/prefetch_ab.py.
"""
import argparse
import datetime
import pathlib
import re
import statistics
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from prefetch_ab import CONFIGS  # noqa: E402  (the same two configurations as the prefetch A/B)
from run_results import cpu_load, parse, pinned  # noqa: E402


def code_bytes(text):
    m = re.search(r"^codes\s+([\d.]+) MiB", text, re.M)
    return float(m.group(1)) if m else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="build/vsearch_bench")
    ap.add_argument("--rerank", default="0,20,1000")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--out", default="results/quantization")
    args = ap.parse_args()
    variants = ["float"] + [f"r{n}" for n in args.rerank.split(",")]
    out = pathlib.Path(args.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)

    def command(variant, bench_args):
        extra = [] if variant == "float" else ["--quantize", "--rerank", variant[1:]]
        return [args.bench] + bench_args + extra

    results, memory = {}, {}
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
                memory[(name, variant)] = (r["mib"], code_bytes(text))
                print(f"run {run + 1}/{args.runs}  {name:24} {variant:6}  load {load}%", flush=True)

    base = "float"
    lines = [f"median QPS over {args.runs} runs (min-max); ratios are to float32, of medians", "",
             "| configuration | row | " + " | ".join(f"recall {v}" for v in variants) + " | " +
             " | ".join(f"QPS {v}" for v in variants) + " | " + " | ".join(f"{v} ÷ float" for v in variants[1:]) +
             " |", "|---|---|" + "---:|" * (3 * len(variants) - 1)]
    for name, _ in CONFIGS:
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
