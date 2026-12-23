"""Tombstone deletes on SIFT-1M: recall and speed before and after deleting a share of the vectors (ADR 0033).

    taskset -c 2 python bench/delete_study.py [--share 0.1] [--passes 3] [--out DIR]

Loads the saved SIFT-1M index (scripts/prefetch_ab.py), searches all 10,000 queries on one thread at efSearch 40 / 80
/ 200 (median of `passes` timed passes after a warm-up), deletes a seeded random `share` of the ids, recomputes the
exact top 10 over the vectors left (brute force, float64), and searches again. Reports recall@10 against the new
truth (and against the old one, to show why the truth must be recomputed), QPS, and how many deleted ids came back
(must be 0).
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
EFS = [40, 80, 200]
K = 10


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth)]))


def measure(index, queries, passes):
    rows = {}
    for ef in EFS:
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
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(REPO / "results" / "delete-study"))
    args = ap.parse_args()
    base, queries = read_fvecs(f"{PREFIX}_base.fvecs"), read_fvecs(f"{PREFIX}_query.fvecs")
    old_truth = read_ivecs(f"{PREFIX}_groundtruth.ivecs")[:, :K]
    index = vsearch.Index.load(str(INDEX))
    before = measure(index, queries, args.passes)

    rng = np.random.default_rng(args.seed)
    gone = rng.choice(len(base), size=int(round(args.share * len(base))), replace=False)
    t0 = time.perf_counter()
    removed = index.remove(gone)
    remove_s = time.perf_counter() - t0
    live = np.setdiff1d(np.arange(len(base)), gone)
    new_truth = live[top(queries, base[live], K)]  # positions among the live rows -> ids
    after = measure(index, queries, args.passes)
    gone_set = np.zeros(len(base), dtype=bool)
    gone_set[gone] = True

    lines = [f"SIFT-1M, M 16, efC 200 (saved index), one thread; {removed:,} of {len(base):,} ids deleted "
             f"({args.share:.0%}, seed {args.seed}) in {remove_s:.3f} s; {len(index):,} live; "
             f"median of {args.passes} passes", "",
             "| efSearch | recall before | recall after (new truth) | recall after (old truth) | QPS before | "
             "QPS after | after ÷ before | deleted ids returned |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ef in EFS:
        ids_b, qps_b = before[ef]
        ids_a, qps_a = after[ef]
        returned = int(gone_set[ids_a[ids_a >= 0]].sum())
        lines.append(f"| {ef} | {recall(ids_b, old_truth):.4f} | {recall(ids_a, new_truth):.4f} | "
                     f"{recall(ids_a, old_truth):.4f} | {qps_b:,.0f} | {qps_a:,.0f} | {qps_a / qps_b:.2f}× | "
                     f"{returned} |")
    out = pathlib.Path(args.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
