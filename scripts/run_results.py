#!/usr/bin/env python3
"""Runs the README results: every configuration in separate processes, interleaved, and summarises them.

    python scripts/run_results.py [--runs 3] [--out results] [--bench build/vsearch_bench] [--skip-200k] [--sift1m]

Each configuration runs --runs times as a separate process (so allocation addresses, clock boost and scheduling
vary between runs, unlike passes inside one process). Runs are interleaved, A B C D A B C D ..., so a burst of
background load hits every configuration rather than one. CPU load is sampled before every run and printed; runs
started above 25% are flagged. Raw outputs go to --out; the summary (median and min-max per row) is printed as
Markdown. Every run is pinned to one logical CPU (--cpu, default 2; core 0 takes most interrupts): unpinned, the
thread moves between cores with different boost behaviour, and quiet runs varied 21% instead of 2% (ADR 0017).
Needs the datasets: scripts/download_siftsmall.sh and scripts/make_clustered.py. ADR 0017.
"""
import argparse
import datetime
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys

SIFT = "data/siftsmall/siftsmall"
C200K = "data/clustered200k/clustered200k"
SIFT1M = "data/sift/sift"

# Timed passes: a pass over 100 queries at 10,000 QPS lasts only 10 ms, too short to time reliably (OS ticks,
# interrupts, boost changes): with 5 such passes a pinned A/B even reversed sign. HNSW rows use 101 passes (about
# 1 s per row); brute force passes already last 0.1-3 s. Day 18, ADR 0017.
CONFIGS = [  # name, title, bench arguments
    ("sift_brute", "SIFT-small, brute force", ["--data", SIFT, "--index", "brute", "--repeats", "5"]),
    ("sift_hnsw", "SIFT-small, HNSW M 16, efC 200",
     ["--data", SIFT, "--index", "hnsw", "--m", "16", "--efc", "200", "--ef", "10,16,20,40,80,160", "--repeats", "101"]),
    ("c200k_brute", "200k clustered, brute force", ["--data", C200K, "--index", "brute", "--repeats", "3"]),
    ("c200k_hnsw", "200k clustered, HNSW M 16, efC 200",
     ["--data", C200K, "--index", "hnsw", "--m", "16", "--efc", "200", "--ef", "10,20,40,100", "--repeats", "101"]),
    # SIFT-1M (only with --sift1m): every run builds its own index (~10+ min), so build time has 3 samples. A pass is
    # all 10,000 queries (1-10 s), so 5 passes. Brute force times the first 1,000 queries (a pass of all 10,000
    # would take ~210 s); recall is exact by definition. February session 3.
    ("sift1m_brute", "SIFT-1M, brute force (first 1,000 queries)",
     ["--data", SIFT1M, "--index", "brute", "--repeats", "3", "--queries", "1000"]),
    ("sift1m_hnsw", "SIFT-1M, HNSW M 16, efC 200",
     ["--data", SIFT1M, "--index", "hnsw", "--m", "16", "--efc", "200", "--ef", "10,20,40,80,120,200",
      "--repeats", "5"]),
]
BASE_SIZE = {"sift": "10,000", "c200k": "200,000", "sift1m": "1,000,000"}  # distances per exact query


def cpu_load():
    """Percent CPU in use right now, or None if this platform has no cheap way to ask."""
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            return float(out)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
    if hasattr(os, "getloadavg"):
        return 100.0 * os.getloadavg()[0] / (os.cpu_count() or 1)
    return None


def pinned(cmd, cpu):
    """The command, run on one logical CPU only (None: unpinned)."""
    if cpu is None:
        return cmd
    if sys.platform == "win32":  # start /affinity takes a hex mask; /wait /b keep it in this console, output piped
        return ["cmd", "/c", "start", "/wait", "/b", "/affinity", format(1 << cpu, "X")] + cmd
    if shutil.which("taskset"):
        return ["taskset", "-c", str(cpu)] + cmd
    sys.exit("can't pin on this platform: pass --no-pin")


def parse(text):
    """Pulls the numbers out of one bench output."""
    r = {"rows": {}}
    m = re.search(r"^env\s+(.*)$", text, re.M)
    r["env"] = m.group(1) if m else "?"
    m = re.search(r"build ([\d.]+) s", text)
    r["build_s"] = float(m.group(1)) if m else None
    m = re.search(r"^memory\s+([\d.]+) MiB = (\d+) B/node", text, re.M)
    r["mib"], r["bytes_per_node"] = (float(m.group(1)), int(m.group(2))) if m else (None, None)
    m = re.search(r"^speed\s+(\d+) QPS", text, re.M)
    if m:  # brute force: one row
        recall = float(re.search(r"^recall@\d+ ([\d.]+)", text, re.M).group(1))
        r["rows"]["exact"] = {"recall": recall, "qps": float(m.group(1)), "dist": None}
    for ef, recall, qps, _us, dist in re.findall(
            r"^\s+(\d+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*$", text, re.M):
        r["rows"][ef] = {"recall": float(recall), "qps": float(qps), "dist": float(dist)}
    m = re.search(r"^check\s+(.*)$", text, re.M)
    r["check"] = m.group(1) if m else None
    m = re.search(r"^process\s+peak memory ([\d.]+) MiB", text, re.M)
    r["peak_mib"] = float(m.group(1)) if m else None
    return r


def spread(values):
    """'median (min-max)' with the range as a share of the median."""
    med = statistics.median(values)
    lo, hi = min(values), max(values)
    pct = 100.0 * (hi - lo) / med if med else 0.0
    return med, f"{med:,.0f} ({lo:,.0f}–{hi:,.0f}; range {pct:.0f}%)"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default="results")
    ap.add_argument("--bench", default="build/vsearch_bench")
    ap.add_argument("--cpu", type=int, default=2, help="logical CPU to pin every run to")
    ap.add_argument("--no-pin", action="store_true", help="let the OS move the thread between cores")
    ap.add_argument("--only", help="comma-separated configuration names, e.g. c200k_hnsw")
    ap.add_argument("--skip-200k", action="store_true", help="only SIFT-small (the 200k build takes minutes)")
    ap.add_argument("--sift1m", action="store_true", help="include SIFT-1M (3 builds: about 40 minutes)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the summary has en dashes and µ; Windows pipes default to cp1252
    bench = os.path.abspath(a.bench)
    if not os.path.exists(bench) and os.path.exists(bench + ".exe"):
        bench += ".exe"
    if not os.path.exists(bench):
        sys.exit(f"no benchmark binary at {bench}: build first (cmake --build build)")
    configs = [c for c in CONFIGS if not (a.skip_200k and c[0].startswith("c200k"))
               and (a.sift1m or a.only or not c[0].startswith("sift1m"))
               and (a.only is None or c[0] in a.only.split(","))]
    if not configs:
        sys.exit("no configuration selected; names: " + ", ".join(c[0] for c in CONFIGS))
    os.makedirs(a.out, exist_ok=True)

    results = {name: [] for name, _, _ in configs}
    loads = []
    for run in range(1, a.runs + 1):
        for name, _title, args in configs:
            load = cpu_load()
            loads.append(load)
            flag = "  <-- busy machine" if load is not None and load > 25 else ""
            print(f"run {run} {name}: CPU {load if load is not None else '?'}% before start{flag}",
                  file=sys.stderr, flush=True)
            proc = subprocess.run(pinned([bench] + args, None if a.no_pin else a.cpu), capture_output=True, text=True)
            log = os.path.join(a.out, f"{name}_run{run}.txt")
            with open(log, "w", encoding="utf-8") as f:
                f.write(f"# CPU load before start: {load}%\n# command: {a.bench} {' '.join(args)}\n")
                f.write(proc.stdout + proc.stderr)
            if proc.returncode != 0:
                sys.exit(f"{name} run {run} failed; see {log}")
            results[name].append(parse(proc.stdout))

    first = next(iter(results.values()))[0]
    known = [x for x in loads if x is not None]
    print(f"Date: {datetime.date.today()}. Machine: {platform.processor() or platform.machine()}, "
          f"{platform.system()} {platform.release()}. Bench: {first['env']}.")
    print(f"{a.runs} separate runs per configuration, interleaved, "
          + ("unpinned" if a.no_pin else f"each pinned to logical CPU {a.cpu}") + "; CPU load before runs: "
          + (f"{min(known):.0f}–{max(known):.0f}%." if known else "not available."))
    for name, title, _ in configs:
        runs = results[name]
        print(f"\n### {title}\n")
        builds = [r["build_s"] for r in runs if r["build_s"] is not None]
        if builds and len(runs[0]["rows"]) > 1:
            print(f"Build: {statistics.median(builds):.1f} s ({min(builds):.1f}–{max(builds):.1f}). "
                  f"Memory: {runs[0]['mib']} MiB ({runs[0]['bytes_per_node']} B/node). Check: {runs[0]['check']}.\n")
        peaks = [r["peak_mib"] for r in runs if r.get("peak_mib")]
        if peaks:
            print(f"Process peak memory (whole process, dataset included): {statistics.median(peaks):,.0f} MiB "
                  f"({min(peaks):,.0f}–{max(peaks):,.0f}).\n")
        print("| efSearch | recall@10 | QPS, median (min–max) | µs/query | distances/query |")
        print("|---|---|---|---|---|")
        for key in runs[0]["rows"]:
            recalls = {r["rows"][key]["recall"] for r in runs}
            dists = {r["rows"][key]["dist"] for r in runs}
            med, text = spread([r["rows"][key]["qps"] for r in runs])
            recall = f"{runs[0]['rows'][key]['recall']:.3f}" + ("" if len(recalls) == 1 else " (VARIES)")
            dist = BASE_SIZE[name.split("_")[0]] if key == "exact" else f"{runs[0]['rows'][key]['dist']:,.0f}"
            if len(dists) > 1:
                dist += " (VARIES)"
            print(f"| {key} | {recall} | {text} | {1e6 / med:,.1f} | {dist} |")


if __name__ == "__main__":
    main()
