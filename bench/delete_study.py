"""Tombstone deletes on SIFT-1M: recall and speed before and after deleting a share of the vectors (ADR 0033).

    taskset -c 2 python bench/delete_study.py [--share 0.1] [--efs 40,80,200] [--passes 3] [--out DIR]

Loads the saved SIFT-1M index (scripts/prefetch_ab.py), searches all 10,000 queries on one thread at efSearch 40 / 80
/ 200 (median of `passes` timed passes after a warm-up), deletes a seeded random `share` of the ids, recomputes the
exact top 10 over the vectors left (brute force, float64), and searches again. Reports recall@10 against the new
truth (and against the old one, to show why the truth must be recomputed), QPS, and how many deleted ids came back
(must be 0). With deletions the search keeps going until it has efSearch *live* results, so at one efSearch it
does more work and finds more; the fair comparison is QPS at equal recall (interpolated between efSearch rows, as
bench/compare.py --equal-recall does), printed when the efSearch rows span the recall levels.
"""
import argparse
import datetime
import pathlib
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from compare import BUILD_DIR, REPO  # noqa: E402
from quantization_study import top  # noqa: E402  (exact top-k by brute force, float64, in chunks)

sys.path.insert(0, str(BUILD_DIR))
sys.path.insert(0, str(REPO / "python"))
import vsearch  # noqa: E402
from vsearch_tools import read_fvecs, read_ivecs  # noqa: E402

PREFIX = REPO / "data" / "sift" / "sift"
INDEX = REPO / "data" / "sift" / "profile-m16-efc200.vsidx"
K = 10
LEVELS = [0.93, 0.95, 0.97, 0.99]


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth)]))


def qps_at(recall_level, points):
    """QPS at a recall level, interpolated in log QPS between the two efSearch rows around it (None if outside)."""
    points = sorted(points)
    for (r0, q0), (r1, q1) in zip(points, points[1:]):
        if r0 <= recall_level <= r1 and r1 > r0:
            t = (recall_level - r0) / (r1 - r0)
            return float(np.exp(np.log(q0) + t * (np.log(q1) - np.log(q0))))
    return None


def measure(index, queries, passes, efs):
    rows = {}
    for ef in efs:
        ids, _ = index.search(queries, k=K, ef=ef, num_threads=1)  # warm-up, and the answers
        times = []
        for _ in range(passes):
            start = time.perf_counter()
            index.search(queries, k=K, ef=ef, num_threads=1)
            times.append(time.perf_counter() - start)
        rows[ef] = (ids, len(queries) / statistics.median(times))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", type=float, default=0.1)
    ap.add_argument("--efs", default="40,80,200")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(REPO / "results" / "delete-study"))
    args = ap.parse_args()
    base, queries = read_fvecs(f"{PREFIX}_base.fvecs"), read_fvecs(f"{PREFIX}_query.fvecs")
    old_truth = read_ivecs(f"{PREFIX}_groundtruth.ivecs")[:, :K]
    efs = [int(e) for e in args.efs.split(",")]
    index = vsearch.Index.load(str(INDEX))
    before = measure(index, queries, args.passes, efs)

    rng = np.random.default_rng(args.seed)
    gone = rng.choice(len(base), size=int(round(args.share * len(base))), replace=False)
    t0 = time.perf_counter()
    removed = index.remove(gone)
    remove_s = time.perf_counter() - t0
    live = np.setdiff1d(np.arange(len(base)), gone)
    new_truth = live[top(queries, base[live], K)]  # positions among the live rows -> ids
    after = measure(index, queries, args.passes, efs)
    gone_set = np.zeros(len(base), dtype=bool)
    gone_set[gone] = True

    lines = [f"SIFT-1M, M 16, efC 200 (saved index), one thread; {removed:,} of {len(base):,} ids deleted "
             f"({args.share:.0%}, seed {args.seed}) in {remove_s:.3f} s; {len(index):,} live; "
             f"median of {args.passes} passes", "",
             "| efSearch | recall before | recall after (new truth) | recall after (old truth) | QPS before | "
             "QPS after | after ÷ before | deleted ids returned |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    curve_b, curve_a = [], []
    for ef in efs:
        ids_b, qps_b = before[ef]
        ids_a, qps_a = after[ef]
        returned = int(gone_set[ids_a[ids_a >= 0]].sum())
        curve_b.append((recall(ids_b, old_truth), qps_b))
        curve_a.append((recall(ids_a, new_truth), qps_a))
        lines.append(f"| {ef} | {recall(ids_b, old_truth):.4f} | {recall(ids_a, new_truth):.4f} | "
                     f"{recall(ids_a, old_truth):.4f} | {qps_b:,.0f} | {qps_a:,.0f} | {qps_a / qps_b:.2f}× | "
                     f"{returned} |")
    lines += ["", "At equal recall@10 (each against its own truth), interpolated:", "",
              "| recall | QPS before | QPS after | after ÷ before |", "|---:|---:|---:|---:|"]
    for level in LEVELS:
        b, a = qps_at(level, curve_b), qps_at(level, curve_a)
        if b is not None and a is not None:
            lines.append(f"| {level} | {b:,.0f} | {a:,.0f} | {a / b:.2f}× |")
    out = pathlib.Path(args.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
