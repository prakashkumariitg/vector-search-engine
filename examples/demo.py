"""A short tour of vsearch: build, search against exact answers, int8 codes, deletes, save and load.

Every claim it prints is checked as it runs; it exits 1 if one fails, so CI runs it as a test (on generated data).
The script for the 2-minute video: docs/demo.md.

    python examples/demo.py                                   # SIFT-small (bash scripts/download_siftsmall.sh)
    python examples/demo.py --base B.fvecs --query Q.fvecs    # any float32 .fvecs pair
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import tempfile
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(os.environ.get("VSEARCH_BUILD_DIR", REPO / "build"))))  # the vsearch module
sys.path.insert(0, str(REPO / "python"))  # vsearch_tools

import vsearch  # noqa: E402
from vsearch_tools import read_fvecs, recall_at_k  # noqa: E402

K = 10
EFS = (10, 20, 40, 80)
RECALL_FLOOR = 0.90  # recall@10 at the largest ef; SIFT-small gives 0.996 at ef 40


def exact_top(queries: np.ndarray, base: np.ndarray, k: int) -> np.ndarray:
    """The exact k nearest rows of base for each query, squared L2 in float64 (ties: smaller row first)."""
    b = base.astype(np.float64)
    q = queries.astype(np.float64)
    d = (q * q).sum(1)[:, None] - 2 * q @ b.T + (b * b).sum(1)[None, :]
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def deleted_returned(ids: np.ndarray, deleted: set[int]) -> int:
    """How many returned ids are deleted ones (padding, -1, is never deleted)."""
    return int(sum(int(i) in deleted for i in ids.ravel()))


def same_answers(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> bool:
    """Identical ids and bit-identical distances."""
    return bool(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


class Demo:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def say(self, text: str) -> None:
        print(text, flush=True)

    def check(self, ok: bool, claim: str) -> None:
        if not ok:
            self.failures.append(claim)
            print(f"  FAILED: {claim}", flush=True)

    def run(self, base: np.ndarray, queries: np.ndarray) -> int:
        n, dim = base.shape
        ids = np.arange(n)
        self.say(f"data: {n:,} x {dim} base vectors, {len(queries):,} queries; recall@{K} against exact search")
        truth = exact_top(queries, base, K)

        # 1. Build: one thread adds in order (the same graph every time); more threads link in parallel.
        index = vsearch.Index(dim=dim, metric="l2", m=16, ef_construction=200)
        t = time.perf_counter()
        index.add(ids, base)
        one = time.perf_counter() - t
        parallel = vsearch.Index(dim=dim, metric="l2", m=16, ef_construction=200)
        t = time.perf_counter()
        parallel.add(ids, base, num_threads=0)
        many = time.perf_counter() - t
        self.say(f"\n1. build (M 16, efConstruction 200): {one:.2f} s on one thread, {many:.2f} s on all "
                 f"{os.cpu_count()} ({one / many:.1f}x)")
        self.check(len(index) == n and len(parallel) == n, "both indexes hold every vector")

        # 2. Search: recall rises with ef; threads split the queries and give identical answers.
        self.say("\n2. search, one thread:\n   ef   recall@10   us/query")
        for ef in EFS:
            t = time.perf_counter()
            found, _ = index.search(queries, k=K, ef=ef)
            us = (time.perf_counter() - t) / len(queries) * 1e6
            recall = recall_at_k(found, truth, K)
            self.say(f"   {ef:>3}   {recall:.4f}     {us:7.1f}")
        self.check(recall >= RECALL_FLOOR, f"recall@{K} at ef {EFS[-1]} is at least {RECALL_FLOOR}")
        same = same_answers(index.search(queries, k=K, ef=40), index.search(queries, k=K, ef=40, num_threads=0))
        self.say(f"   all threads: answers identical to one thread: {same}")
        self.check(same, "search on all threads gives the one-thread answers")

        # 3. int8 codes: one byte per value; re-ranking the best 2k candidates with the floats recovers the recall.
        quantizer = vsearch.ScalarQuantizer.train(base)
        codes, clamped = quantizer.encode(base)
        decoded = quantizer.decode(codes)
        candidates = exact_top(queries, decoded, 2 * K)
        codes_only = recall_at_k(candidates[:, :K], truth, K)
        reranked = np.array([c[np.argsort(((base[c] - q) ** 2).sum(1), kind="stable")][:K]
                             for q, c in zip(queries.astype(np.float64), candidates)])
        rerank = recall_at_k(reranked, truth, K)
        self.say(f"\n3. int8 codes: {base.nbytes / 2**20:.1f} MiB of floats -> {codes.nbytes / 2**20:.1f} MiB of codes "
                 f"({base.nbytes // codes.nbytes}x smaller); recall@{K} {codes_only:.4f} with codes alone, "
                 f"{rerank:.4f} re-ranking the best {2 * K} with floats")
        self.check(codes.nbytes * 4 == base.nbytes, "codes take a quarter of the floats' memory")
        self.check(rerank >= codes_only, "re-ranking never loses recall")

        # 4. Deletes: each query's true nearest neighbour, then 10% more at random; none may come back.
        rng = np.random.default_rng(1)
        gone = set(int(i) for i in truth[:, 0]) | set(int(i) for i in rng.choice(n, n // 10, replace=False))
        removed = index.remove(np.array(sorted(gone)))
        found, _ = index.search(queries, k=K, ef=EFS[-1])
        live = np.array(sorted(set(range(n)) - gone))
        recall = recall_at_k(found, live[exact_top(queries, base[live], K)], K)
        returned = deleted_returned(found, gone)
        self.say(f"\n4. deleted {removed:,} vectors (every query's nearest neighbour and 10% more): "
                 f"deleted ids returned: {returned}; recall@{K} at ef {EFS[-1]} against the survivors: {recall:.4f}")
        self.check(removed == len(gone), "remove reports every id it deleted")
        self.check(returned == 0, "no deleted id is ever returned")
        self.check(recall >= RECALL_FLOOR, f"recall after deleting stays at least {RECALL_FLOOR}")

        # 5. Files: refused while deletions exist (format v1 can't record them); a round trip gives the same
        # answers; a damaged file is rejected before it is searched.
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "demo.vsidx"
            try:
                index.save(path)
                refused = False
            except RuntimeError:
                refused = True
            parallel.save(path)
            loaded = vsearch.Index.load(path)
            same = same_answers(parallel.search(queries, k=K, ef=40), loaded.search(queries, k=K, ef=40))
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 0xFF
            path.write_bytes(bytes(data))
            try:
                vsearch.Index.load(path)
                rejected = False
            except vsearch.FormatError:
                rejected = True
        self.say(f"\n5. save with deletions refused: {refused}; saved and loaded: answers identical: {same}; "
                 f"one byte flipped: load rejected: {rejected}")
        self.check(refused, "save refuses while vectors are deleted")
        self.check(same, "a loaded index gives the same answers")
        self.check(rejected, "a damaged file is rejected")

        if self.failures:
            self.say(f"\n{len(self.failures)} claim(s) failed")
            return 1
        self.say("\nevery claim checked")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    data = pathlib.Path(os.environ.get("VSEARCH_DATA_DIR", REPO / "data")) / "siftsmall"
    parser.add_argument("--base", default=data / "siftsmall_base.fvecs", type=pathlib.Path)
    parser.add_argument("--query", default=data / "siftsmall_query.fvecs", type=pathlib.Path)
    args = parser.parse_args(argv)
    if not args.base.exists():
        print(f"{args.base} not found: run `bash scripts/download_siftsmall.sh`, or pass --base and --query")
        return 2
    return Demo().run(read_fvecs(args.base), read_fvecs(args.query))


if __name__ == "__main__":
    sys.exit(main())
