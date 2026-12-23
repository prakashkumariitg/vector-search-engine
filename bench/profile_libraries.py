"""Hardware counters per query for vsearch, hnswlib and FAISS, measured the same way (ADR 0029). Linux / WSL2, perf.

    python bench/profile_libraries.py [--ef 80] [--passes 5] [--cpu 2] [--out DIR]

Each library's SIFT-1M index (M 16, efConstruction 200, built on 16 threads) is built once and saved under data/sift/
(reused if there). Then, for each library and each event group, one process loads its index, runs an untimed warm-up
pass, and runs `passes` passes over the 10,000 queries on one thread pinned to one CPU, with the counters on only
around those passes: perf stat --delay=-1 --control, the worker writing "enable" / "disable" into a FIFO. Count / (passes
x queries) is one query. One process per (library, group); the order rotates between groups.
"""
import argparse
import datetime
import os
import pathlib
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from compare import BUILD_DIR, REPO  # noqa: E402
from profile_summary import derived, read_perf_csv  # noqa: E402

LIBRARIES = ["vsearch", "hnswlib", "faiss"]
PREFIX = REPO / "data" / "sift" / "sift"
# Six Zen 3 core counters per group, as bench/profile_search.sh.
GROUPS = [
    "cycles:u,instructions:u,L1-dcache-loads:u,L1-dcache-load-misses:u,l2_cache_req_stat.ls_rd_blk_c:u,"
    "ls_dmnd_fills_from_sys.mem_io_local:u",
    "cycles:u,ls_dmnd_fills_from_sys.lcl_l2:u,ls_dmnd_fills_from_sys.int_cache:u,ls_hw_pf_dc_fills.mem_io_local:u,"
    "ls_sw_pf_dc_fills.mem_io_local:u,ex_ret_instr:u",
]


def index_path(library):
    return REPO / "data" / "sift" / f"compare-{library}-m16-efc200.idx"


def perf_command(events, csv_path, ctl, ack, worker_args):
    """perf stat with the counters off until the worker enables them through the control FIFO."""
    return ["perf", "stat", "-x,", "-e", events, "-o", str(csv_path), "--delay=-1", f"--control=fifo:{ctl},{ack}",
            "--"] + worker_args


def per_query(counts, passes, queries):
    return {event: value / (passes * queries) for event, value in counts.items()}


def open_index(library, dim, build):
    """The library's saved index, built (16 threads) and saved first if it isn't there."""
    import numpy as np

    path = index_path(library)
    if library == "vsearch":
        import vsearch

        if path.exists():
            return vsearch.Index.load(str(path))
        index = vsearch.Index(dim, metric="l2", m=16, ef_construction=200, seed=42)
        index.add(np.arange(len(build)), build, num_threads=16)
        index.save(str(path))
        return index
    if library == "hnswlib":
        import hnswlib

        index = hnswlib.Index(space="l2", dim=dim)
        if path.exists():
            index.load_index(str(path))
        else:
            index.init_index(max_elements=len(build), M=16, ef_construction=200, random_seed=42)
            index.add_items(build, np.arange(len(build)), num_threads=16)
            index.save_index(str(path))
        return index
    if library == "faiss":
        import faiss

        if path.exists():
            return faiss.read_index(str(path))
        faiss.omp_set_num_threads(16)
        index = faiss.IndexHNSWFlat(dim, 16)
        index.hnsw.efConstruction = 200
        index.add(build)
        faiss.write_index(index, str(path))
        return index
    raise ValueError(library)


def worker(library, ef, passes, ctl, ack):
    sys.path.insert(0, str(BUILD_DIR))
    sys.path.insert(0, str(REPO / "python"))
    from vsearch_tools import read_fvecs

    queries = read_fvecs(f"{PREFIX}_query.fvecs")
    base = None if index_path(library).exists() else read_fvecs(f"{PREFIX}_base.fvecs")
    index = open_index(library, queries.shape[1], base)
    if library == "vsearch":
        def search():
            index.search(queries, k=10, ef=ef, num_threads=1)
    elif library == "hnswlib":
        index.set_ef(ef)
        index.set_num_threads(1)

        def search():
            index.knn_query(queries, k=10, num_threads=1)
    else:
        import faiss

        faiss.omp_set_num_threads(1)
        index.hnsw.efSearch = ef

        def search():
            index.search(queries, 10)
    if ctl is None:  # building only
        return
    search()  # warm-up, not counted
    ctl_fd, ack_fd = os.open(ctl, os.O_WRONLY), os.open(ack, os.O_RDWR)

    def tell(command):
        os.write(ctl_fd, command + b"\n")
        os.read(ack_fd, 16)  # "ack\n": counting has changed state

    tell(b"enable")
    start = time.perf_counter()
    for _ in range(passes):
        search()
    seconds = time.perf_counter() - start
    tell(b"disable")
    print(f"{library}: {passes * len(queries) / seconds:,.0f} QPS while counting", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ef", type=int, default=80)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--out", default=str(REPO / "results" / "profile-libraries"))
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--ctl", help=argparse.SUPPRESS)
    ap.add_argument("--ack", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        worker(args.worker, args.ef, args.passes, args.ctl, args.ack)
        return 0

    for library in LIBRARIES:  # build and save any missing index first, unpinned (16 build threads)
        if not index_path(library).exists():
            print(f"building {library} ...", flush=True)
            subprocess.run([sys.executable, __file__, "--worker", library], check=True)
    out = pathlib.Path(args.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    queries = 10_000
    per = {library: {} for library in LIBRARIES}
    for g, events in enumerate(GROUPS):
        order = LIBRARIES[g % 3:] + LIBRARIES[:g % 3]
        for library in order:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                ctl, ack = os.path.join(tmp, "ctl"), os.path.join(tmp, "ack")
                os.mkfifo(ctl)
                os.mkfifo(ack)
                csv_path = out / f"{library}-g{g + 1}.csv"
                worker_args = ["taskset", "-c", str(args.cpu), sys.executable, __file__, "--worker", library,
                               "--ef", str(args.ef), "--passes", str(args.passes), "--ctl", ctl, "--ack", ack]
                text = subprocess.run(perf_command(events, csv_path, ctl, ack, worker_args), capture_output=True,
                                      text=True, check=True).stdout
                (out / f"{library}-g{g + 1}.txt").write_text(text, encoding="utf-8")
                print(text.strip(), flush=True)
            for event, value in per_query(read_perf_csv(csv_path), args.passes, queries).items():
                per[library].setdefault(event, value)

    events = list(per[LIBRARIES[0]])
    lines = [f"Counters per query, SIFT-1M, efSearch {args.ef}, one thread pinned to CPU {args.cpu}, "
             f"{args.passes} passes counted per process", "",
             "| event | " + " | ".join(LIBRARIES) + " |", "|---|" + "---:|" * len(LIBRARIES)]
    for event in events:
        lines.append(f"| {event} | " + " | ".join(f"{per[lib].get(event, 0):,.0f}" for lib in LIBRARIES) + " |")
    for key in ("IPC", "L1 miss rate"):
        cells = []
        for lib in LIBRARIES:
            value = derived(per[lib]).get(key)
            cells.append("–" if value is None else (f"{value:.2f}" if key == "IPC" else f"{value:.1%}"))
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
