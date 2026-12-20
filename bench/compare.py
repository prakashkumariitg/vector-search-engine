#!/usr/bin/env python3
"""vsearch against hnswlib and FAISS, measured the same way (ANN-Benchmarks method, ADR 0017 rules). Linux / WSL
only.

    python bench/compare.py [--config bench/compare_config.json] [--out bench/results] [--runs N] [--cpu C]
                            [--interval S] [--data PREFIX]

Fairness, enforced here rather than promised:
  * the same float32 arrays, matched parameters (M, efConstruction, the ef sweep, k), the same seed value;
  * the same threads: config "threads" for search and "build_threads" for building (default: threads), passed to
    every library (vsearch num_threads, hnswlib num_threads, FAISS omp_set_num_threads); with one search thread
    every search is pinned to one CPU (taskset, or the worker pins itself after a multi-threaded build), with
    more it is not (ADR 0026);
  * the same batch API: one call per pass with all queries, so Python's per-call cost is paid alike;
  * only queries are timed (build time reported apart); one untimed warm-up pass per ef; each ef is timed over
    passes repeated until --interval seconds have passed (a 100-query pass lasts milliseconds: too short alone);
  * optional latency ("latency_queries": N): each of the first N queries timed alone, one thread, per ef; p50 and
    p99 (every library pays the same Python per-call cost);
  * every (library, run) is a separate process; runs are interleaved with the order rotating (A B C, B C A, ...),
    so drift and background load hit every library.
Output, in a new folder under --out: runs.csv (every run), summary.csv (median and min-max QPS per ef), the
config used and environment.json (CPU, kernel, compilers and flags, package versions, git commit).
"""
import argparse
import csv
import datetime
import importlib.metadata
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "bench" / "compare_config.json"
BUILD_DIR = pathlib.Path(os.environ.get("VSEARCH_BUILD_DIR", REPO / "build"))
# hnswlib built without -march=native (bench/install_hnswlib_nonative.sh), library name "hnswlib-nonative": it
# separates what hnswlib's AVX build buys from the rest of the gap.
NONATIVE_DIR = pathlib.Path(os.environ.get("VSEARCH_HNSWLIB_NONATIVE", REPO / ".hnswlib-nonative"))

RUN_FIELDS = ["library", "run", "position", "ef", "recall", "qps", "queries", "seconds", "build_s", "threads",
              "build_threads", "p50_us", "p99_us", "load_before"]
SUMMARY_FIELDS = ["library", "ef", "recall", "qps_median", "qps_min", "qps_max", "build_s_median", "build_s_min",
                  "build_s_max", "p50_us", "p99_us", "runs"]


# --- pieces with tests (python/tests/test_compare.py) -----------------------------------------------------------


def schedule(libraries, runs):
    """Run order, rotated each run (A B C, B C A, C A B, ...): every library takes every position in turn. With two
    libraries this alternates (A B, B A)."""
    n = len(libraries)
    return [[libraries[(r + i) % n] for i in range(n)] for r in range(runs)]


def pinned(cmd, cpu):
    """The command, pinned to one logical CPU with taskset (None: unpinned)."""
    return cmd if cpu is None else ["taskset", "-c", str(cpu)] + list(cmd)


def measure_qps(search, n_queries, min_seconds, clock=time.perf_counter):
    """Calls search() (one pass over n_queries) until min_seconds have passed. Returns (qps, queries, seconds)."""
    passes = 0
    start = clock()
    while True:
        search()
        passes += 1
        elapsed = clock() - start
        if elapsed >= min_seconds:
            return passes * n_queries / elapsed, passes * n_queries, elapsed


def summarise(rows):
    """Per (library, ef): recall, and median / min / max of QPS and build time over runs, from runs.csv rows."""
    groups = {}
    for row in rows:
        groups.setdefault((row["library"], int(row["ef"])), []).append(row)
    out = []
    for (library, ef), group in sorted(groups.items()):
        qps = [float(r["qps"]) for r in group]
        build = [float(r["build_s"]) for r in group]
        recalls = sorted({float(r["recall"]) for r in group})
        serial = all(int(r.get("build_threads") or 1) == 1 for r in group)
        if len(recalls) > 1 and serial:  # one-thread builds are deterministic: a difference means a change
            print(f"WARNING: {library} ef {ef}: recall differs between runs: {recalls}", file=sys.stderr)
        out.append({"library": library, "ef": ef, "recall": statistics.median(float(r["recall"]) for r in group),
                    "qps_median": statistics.median(qps), "qps_min": min(qps), "qps_max": max(qps),
                    "build_s_median": statistics.median(build), "build_s_min": min(build),
                    "build_s_max": max(build), "p50_us": median_or_blank(group, "p50_us"),
                    "p99_us": median_or_blank(group, "p99_us"), "runs": len(group)})
    return out


def median_or_blank(group, key):
    values = [float(r[key]) for r in group if r.get(key) not in (None, "")]
    return statistics.median(values) if values else ""


def percentile(values, p):
    """The p-quantile by the nearest-rank rule: the smallest value with at least p of the values at or below it."""
    ordered = sorted(values)
    return ordered[min(len(ordered), max(1, math.ceil(p * len(ordered)))) - 1]


def qps_at_recall(points, target):
    """QPS a library reaches at exactly `target` recall, read off its curve: log(QPS) interpolated linearly in
    recall between the two sweep points around the target. points: (recall, qps) pairs. None outside the curve
    (never extrapolated)."""
    pts = sorted(points)
    for (r0, q0), (r1, q1) in zip(pts, pts[1:]):
        if r0 <= target <= r1:
            if r1 == r0:
                return max(q0, q1)
            t = (target - r0) / (r1 - r0)
            return math.exp(math.log(q0) + t * (math.log(q1) - math.log(q0)))
    return None


def equal_recall_table(summary, targets=(0.90, 0.95, 0.97, 0.99, 0.995)):
    """Rows of (target, {library: qps or None}) from summary rows: the comparison at equal recall."""
    curves = {}
    for s in summary:
        curves.setdefault(s["library"], []).append((float(s["recall"]), float(s["qps_median"])))
    return [(t, {lib: qps_at_recall(pts, t) for lib, pts in sorted(curves.items())}) for t in targets]


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def shown_path(path):
    """A path as recorded in published results: relative to the repository or the home folder, never absolute."""
    path = pathlib.Path(path).resolve()
    for root, prefix in ((REPO.resolve(), ""), (pathlib.Path.home().resolve(), "~/")):
        if path.is_relative_to(root):
            return prefix + path.relative_to(root).as_posix()
    return path.name


def environment():
    """What the numbers depend on: hardware, OS, compilers and flags, package versions, code version."""

    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=REPO).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return None

    def cpu_model():
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
        return platform.processor() or None

    def os_name():
        try:
            for line in open("/etc/os-release", encoding="utf-8"):
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
        except OSError:
            pass
        return platform.platform()

    def cmake_cache(key):
        try:
            for line in open(BUILD_DIR / "CMakeCache.txt", encoding="utf-8"):
                if line.startswith(key + ":"):
                    return line.split("=", 1)[1].strip()
        except OSError:
            pass
        return None

    def version(package):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None

    build_type = cmake_cache("CMAKE_BUILD_TYPE")
    return {
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "os": os_name(),
        "kernel": platform.release(),
        "wsl": "microsoft" in platform.release().lower(),
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "hnswlib": version("hnswlib"),
        "faiss": version("faiss-cpu"),
        "pybind11": version("pybind11"),
        "compiler": ((run(["g++", "--version"]) or "").splitlines() or [None])[0],
        "vsearch_build": {"build_type": build_type,
                          "cxx_flags": cmake_cache("CMAKE_CXX_FLAGS"),
                          "cxx_flags_for_build_type": cmake_cache(f"CMAKE_CXX_FLAGS_{(build_type or '').upper()}")},
        "hnswlib_build": "pip from source: setup.py adds -O3 -march=native (SSE/AVX distances) unless "
                         f"HNSWLIB_NO_NATIVE is set (set now: {bool(os.environ.get('HNSWLIB_NO_NATIVE'))})",
        "hnswlib_nonative_build": (f"{shown_path(NONATIVE_DIR)}: built with HNSWLIB_NO_NATIVE=1 (-O3 only: SSE distances, "
                                   "no AVX; bench/install_hnswlib_nonative.sh)") if NONATIVE_DIR.exists() else None,
        "git_commit": run(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "status", "--porcelain", "--untracked-files=no"])),
    }


# --- one (library, run): a separate process --------------------------------------------------------------------


def worker(library, config):
    """Builds one library's index and times the ef sweep. Prints one JSON line: build time and rows."""
    sys.path.insert(0, str(BUILD_DIR))
    sys.path.insert(0, str(REPO / "python"))
    import numpy as np
    from vsearch_tools import read_fvecs, read_ivecs, recall_at_k

    prefix = config["dataset"] if os.path.isabs(config["dataset"]) else str(REPO / config["dataset"])
    base, queries = read_fvecs(f"{prefix}_base.fvecs"), read_fvecs(f"{prefix}_query.fvecs")
    truth = read_ivecs(f"{prefix}_groundtruth.ivecs")
    k, m, efc, seed = config["k"], config["m"], config["ef_construction"], config["seed"]
    threads = config.get("threads", 1)
    build_threads = config.get("build_threads", threads)
    ids = np.arange(len(base))

    start = time.perf_counter()
    if library == "vsearch":
        import vsearch

        index = vsearch.Index(base.shape[1], metric="l2", m=m, ef_construction=efc, seed=seed)
        index.add(ids, base, num_threads=build_threads)

        def searcher(ef, n=None):
            n = threads if n is None else n
            return lambda q=queries: index.search(q, k=k, ef=ef, num_threads=n)[0]
    elif library in ("hnswlib", "hnswlib-nonative"):
        if library == "hnswlib-nonative":
            sys.path.insert(0, str(NONATIVE_DIR))
        import hnswlib

        # Never time one build under the other's name: check where the module was loaded from.
        from_nonative = pathlib.Path(hnswlib.__file__).resolve().is_relative_to(NONATIVE_DIR.resolve())
        if from_nonative != (library == "hnswlib-nonative"):
            raise RuntimeError(f"{library}: hnswlib was loaded from {hnswlib.__file__}")
        index = hnswlib.Index(space="l2", dim=base.shape[1])
        index.init_index(max_elements=len(base), M=m, ef_construction=efc, random_seed=seed)
        index.set_num_threads(threads)  # its default for calls without num_threads: all cores unless set
        index.add_items(base, ids, num_threads=build_threads)

        def searcher(ef, n=None):
            n = threads if n is None else n
            index.set_ef(ef)
            return lambda q=queries: index.knn_query(q, k=k, num_threads=n)[0]
    elif library == "faiss":
        import faiss

        # Same algorithm, its own code: M links (2M on layer 0), efConstruction, efSearch; its level seed is fixed
        # inside FAISS and can't be set. Threads through OpenMP.
        faiss.omp_set_num_threads(build_threads)
        index = faiss.IndexHNSWFlat(base.shape[1], m)
        index.hnsw.efConstruction = efc
        index.add(base)

        def searcher(ef, n=None):
            n = threads if n is None else n
            index.hnsw.efSearch = ef

            def search(q=queries):
                faiss.omp_set_num_threads(n)
                return index.search(q, k)[1]
            return search
    else:
        raise ValueError(f"unknown library {library}")
    build_s = time.perf_counter() - start
    # A multi-threaded build runs unpinned (see compare()); one-thread searches are then pinned here, on the calling
    # thread, which is where all three libraries run a one-thread search.
    if build_threads > 1 and threads == 1 and config.get("cpu") is not None:
        os.sched_setaffinity(0, {config["cpu"]})

    rows = []
    for ef in config["efs"]:
        search = searcher(ef)
        found = search()  # warm-up pass, untimed; its answers give recall (search is deterministic)
        qps, n, seconds = measure_qps(search, len(queries), config["interval_s"])
        row = {"ef": ef, "recall": recall_at_k(found, truth, k), "qps": qps, "queries": n, "seconds": seconds}
        n_lat = min(config.get("latency_queries", 0), len(queries))
        if n_lat:  # each query alone, one thread; 1-row slices are views: no copy is timed
            one = searcher(ef, 1)
            times = []
            for q in range(n_lat):
                t0 = time.perf_counter()
                one(queries[q:q + 1])
                times.append(1e6 * (time.perf_counter() - t0))
            row["p50_us"], row["p99_us"] = percentile(times, 0.50), percentile(times, 0.99)
        rows.append(row)
    print(json.dumps({"library": library, "build_s": build_s, "threads": threads, "build_threads": build_threads,
                      "rows": rows}))


# --- the whole comparison --------------------------------------------------------------------------------------


def load_average():
    return round(100.0 * os.getloadavg()[0] / (os.cpu_count() or 1), 1) if hasattr(os, "getloadavg") else None


def compare(config, out_root):
    if "hnswlib-nonative" in config["libraries"] and not NONATIVE_DIR.exists():
        sys.exit(f"hnswlib-nonative needs {NONATIVE_DIR}: run bench/install_hnswlib_nonative.sh first")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = pathlib.Path(config["dataset"]).name
    out = pathlib.Path(out_root) / f"{name}-{stamp}"
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    env = environment()
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    if config.get("threads", 1) > 1 and config["cpu"] is not None:
        sys.exit("several search threads pinned to one CPU would measure one core: set \"cpu\": null (or --cpu -1)")
    print(f"{env['cpu']}; {env['os']}; kernel {env['kernel']}; "
          + (f"pinned to CPU {config['cpu']}" if config["cpu"] is not None else "not pinned")
          + f"; {config.get('threads', 1)} search / {config.get('build_threads', config.get('threads', 1))} build "
          "threads; "
          f"{config['runs']} runs, {config['interval_s']} s per ef; results in {out}")

    rows = []
    for run, order in enumerate(schedule(config["libraries"], config["runs"])):
        for position, library in enumerate(order):
            load = load_average()
            cmd = pinned([sys.executable, str(pathlib.Path(__file__).resolve()), "--worker", library,
                          "--worker-config", str(out / "config.json")],
                         config["cpu"] if config.get("build_threads", config.get("threads", 1)) == 1 else None)
            done = subprocess.run(cmd, check=True, capture_output=True, text=True)
            result = json.loads(done.stdout.strip().splitlines()[-1])
            print(f"run {run + 1} {library:8s} build {result['build_s']:6.2f} s, load before {load}%"
                  + ("  (high load)" if load is not None and load > 25 else ""))
            for r in result["rows"]:
                rows.append({"library": library, "run": run + 1, "position": position, "build_s": result["build_s"],
                             "threads": result["threads"], "build_threads": result["build_threads"],
                             "load_before": load, **r})
    write_csv(out / "runs.csv", RUN_FIELDS, rows)
    summary = summarise(rows)
    write_csv(out / "summary.csv", SUMMARY_FIELDS, summary)

    print(f"\n| library | ef | recall@{config['k']} | QPS median (min-max) | build s median |")
    print("|---|---:|---:|---:|---:|")
    for s in summary:
        print(f"| {s['library']} | {s['ef']} | {s['recall']:.4f} | {s['qps_median']:,.0f} "
              f"({s['qps_min']:,.0f}-{s['qps_max']:,.0f}) | {s['build_s_median']:.2f} |")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=str(REPO / "bench" / "results"))
    parser.add_argument("--runs", type=int)
    parser.add_argument("--cpu", type=int, help="logical CPU to pin to; -1: unpinned")
    parser.add_argument("--interval", type=float, help="seconds of timed passes per ef")
    parser.add_argument("--data", help="dataset prefix, e.g. data/siftsmall/siftsmall")
    parser.add_argument("--equal-recall", metavar="RESULTS", help="print QPS at equal recall from a results folder")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--worker-config", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.equal_recall:
        with open(pathlib.Path(args.equal_recall) / "summary.csv", newline="", encoding="utf-8") as f:
            table = equal_recall_table(list(csv.DictReader(f)))
        libs = list(table[0][1])
        print("| recall@10 | " + " | ".join(f"{lib} QPS" for lib in libs) + " | " +
              " | ".join(f"{lib} / vsearch" for lib in libs if lib != "vsearch") + " |")
        print("|---:|" + "---:|" * (2 * len(libs) - 1))
        for t, q in table:
            cells = [f"{q[lib]:,.0f}" if q[lib] else "–" for lib in libs]
            ratios = [f"{q[lib] / q['vsearch']:.2f}×" if q[lib] and q.get("vsearch") else "–"
                      for lib in libs if lib != "vsearch"]
            print(f"| {t} | " + " | ".join(cells + ratios) + " |")
        return
    if args.worker:
        worker(args.worker, json.loads(pathlib.Path(args.worker_config).read_text(encoding="utf-8")))
        return
    config = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    config.pop("comment", None)
    for key, value in (("runs", args.runs), ("cpu", args.cpu), ("interval_s", args.interval), ("dataset", args.data)):
        if value is not None:
            config[key] = value
    if config["cpu"] == -1:
        config["cpu"] = None
    compare(config, args.out)


if __name__ == "__main__":
    main()
