"""Writes a synthetic clustered dataset bigger than the CPU's L3 cache, with exact ground truth.

    python scripts/make_clustered.py [N] [OUT_PREFIX]      (defaults: 200000, data/clustered200k/clustered200k)

Gaussian clusters (1,000 centres, spread 0.3 around N(0, 1) centres) in 128 dimensions, float32, seed 7.
Writes OUT_PREFIX_base.fvecs, _query.fvecs (100 queries drawn the same way) and _groundtruth.ivecs (top-100 by
squared L2, computed in float64; ties broken by id, like the library). Used on Day 15 to test memory layout on data
that doesn't fit in cache: 200,000 x 128 x 4 B = 100 MB, against a 16 MB L3.
"""
import os
import sys

import numpy as np


def write_vecs(path, rows, dtype):
    rows = np.ascontiguousarray(rows, dtype=dtype)
    n, d = rows.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = rows.view(np.int32)
    out.tofile(path)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
    prefix = sys.argv[2] if len(sys.argv) > 2 else "data/clustered200k/clustered200k"
    dim, clusters, spread, nq, depth = 128, 1000, 0.3, 100, 100
    rng = np.random.default_rng(7)
    centres = rng.standard_normal((clusters, dim))

    def draw(count):
        return (centres[rng.integers(0, clusters, count)] + spread * rng.standard_normal((count, dim))).astype(np.float32)

    base, queries = draw(n), draw(nq)
    b64 = base.astype(np.float64)
    norms = (b64 * b64).sum(axis=1)
    truth = np.empty((nq, depth), dtype=np.int32)
    for i, q in enumerate(queries.astype(np.float64)):
        d = norms - 2.0 * (b64 @ q) + q @ q
        top = np.argpartition(d, depth)[: depth + 50]          # a margin, then an exact sort with id tie-break
        top = top[np.lexsort((top, d[top]))][:depth]
        truth[i] = top
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    write_vecs(prefix + "_base.fvecs", base, np.float32)
    write_vecs(prefix + "_query.fvecs", queries, np.float32)
    write_vecs(prefix + "_groundtruth.ivecs", truth.view(np.float32), np.float32)
    print(f"wrote {prefix}_*: {n} x {dim} base ({base.nbytes / 2**20:.0f} MiB), {nq} queries, top-{depth} truth")


if __name__ == "__main__":
    main()
