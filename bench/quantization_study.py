"""What int8 scalar quantization costs in recall, before any graph (ADR 0030). Brute force, so only the quantizer
is measured: an index search can only lose more.

    python bench/quantization_study.py [--queries 10000] [--out DIR]

For each dataset: train the quantizer on the base vectors, encode and decode them; for each query, rank all base
vectors by the asymmetric distance (query in float32, base decoded) and take the R best; re-rank those R with the
exact float32 distances; recall@10 against the exact top 10. R = 10 is "codes only" (re-ranking 10 can't change
recall@10). Datasets: SIFT-small and SIFT-1M (whole-number 8-bit descriptors: nearly lossless by construction) and a
seeded synthetic float set (clustered Gaussian, labelled synthetic) where precision actually matters.
"""
import argparse
import datetime
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from compare import BUILD_DIR, REPO  # noqa: E402

sys.path.insert(0, str(BUILD_DIR))
sys.path.insert(0, str(REPO / "python"))
import vsearch  # noqa: E402
from vsearch_tools import read_fvecs, read_ivecs  # noqa: E402

K = 10
RERANK = [10, 20, 40, 100]


def synthetic(n=100_000, nq=1_000, dim=128, centres=100, seed=1):
    """Clustered Gaussian floats: centres N(0, 1), points = centre + N(0, 0.5). Seeded; synthetic, not real data."""
    rng = np.random.default_rng(seed)
    c = rng.normal(0, 1, size=(centres, dim)).astype(np.float32)
    base = (c[rng.integers(centres, size=n)] + rng.normal(0, 0.5, size=(n, dim))).astype(np.float32)
    queries = (c[rng.integers(centres, size=nq)] + rng.normal(0, 0.5, size=(nq, dim))).astype(np.float32)
    return base, queries, None


def top(queries, base, r, chunk=100):
    """Indices of the r nearest base rows per query (squared L2, float64 so ranking noise isn't ours), nearest first."""
    base64 = base.astype(np.float64)
    norms = (base64 ** 2).sum(axis=1)
    out = np.empty((len(queries), r), dtype=np.int64)
    for s in range(0, len(queries), chunk):
        d = norms[None, :] - 2.0 * (queries[s:s + chunk].astype(np.float64) @ base64.T)  # + |q|^2: same for all rows
        idx = np.argpartition(d, r - 1, axis=1)[:, :r]
        order = np.take_along_axis(d, idx, axis=1).argsort(axis=1)
        out[s:s + chunk] = np.take_along_axis(idx, order, axis=1)
    return out


def rerank(queries, base, candidates):
    """Re-sort each query's candidates by exact float distance; return the first K."""
    q = queries.astype(np.float64)[:, None, :]
    d = ((base[candidates].astype(np.float64) - q) ** 2).sum(axis=2)
    return np.take_along_axis(candidates, d.argsort(axis=1, kind="stable")[:, :K], axis=1)


def recall(found, truth):
    return float(np.mean([len(set(f) & set(t)) / K for f, t in zip(found, truth)]))


def study(name, base, queries, truth):
    t0 = time.perf_counter()
    q = vsearch.ScalarQuantizer.train(base)
    codes, clamped = q.encode(base)
    decoded = q.decode(codes)
    if truth is None:
        truth = top(queries, base, K)
    truth = truth[:, :K]
    approx = top(queries, decoded, max(RERANK))
    err = np.abs(decoded - base)
    row = {"dataset": name, "n": len(base), "queries": len(queries), "dim": base.shape[1], "clamped": clamped,
           "mean step": float(q.step.mean()), "max abs error": float(err.max()),
           "max error / step": float((err / np.where(q.step > 0, q.step, 1)).max())}
    for r in RERANK:
        row[f"R={r}"] = recall(rerank(queries, base, approx[:, :r]), truth)
    row["exact"] = recall(top(queries, base, K), truth)
    row["seconds"] = time.perf_counter() - t0
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", type=int, default=10_000)
    ap.add_argument("--out", default=str(REPO / "results" / "quantization-study"))
    args = ap.parse_args()
    rows = []
    datasets = [("SIFT-small", REPO / "data" / "siftsmall" / "siftsmall"), ("SIFT-1M", REPO / "data" / "sift" / "sift")]
    for name, prefix in datasets:
        if not pathlib.Path(f"{prefix}_base.fvecs").exists():
            print(f"{name}: no data, skipped")
            continue
        base, queries = read_fvecs(f"{prefix}_base.fvecs"), read_fvecs(f"{prefix}_query.fvecs")[:args.queries]
        truth = read_ivecs(f"{prefix}_groundtruth.ivecs")[:args.queries]
        rows.append(study(name, base, queries, truth))
        print(rows[-1], flush=True)
    rows.append(study("synthetic float (clustered Gaussian)", *synthetic()))
    print(rows[-1], flush=True)

    dim = 128
    lines = ["Recall@10 of brute force on int8 codes, re-ranking the best R with float32 (R=10: codes only)", "",
             "| dataset | n | queries | clamped | max error / step | " + " | ".join(f"R={r}" for r in RERANK) +
             " | float32 exact |", "|---|---:|---:|---:|---:|" + "---:|" * (len(RERANK) + 1)]
    for row in rows:
        lines.append(f"| {row['dataset']} | {row['n']:,} | {row['queries']:,} | {row['clamped']} | "
                     f"{row['max error / step']:.3f} | " + " | ".join(f"{row[f'R={r}']:.4f}" for r in RERANK) +
                     f" | {row['exact']:.4f} |")
    lines += ["", f"Bytes per {dim}-dimension vector: float32 {4 * dim}, int8 codes {dim} (4x less), codes kept with "
              f"float32 for re-ranking {5 * dim}."]
    out = pathlib.Path(args.out) / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
