"""Finds the built module and the C++ reference tool. Build first (scripts/setup_wsl.sh does), or set VSEARCH_BUILD_DIR."""

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

BUILD_DIR = pathlib.Path(os.environ.get("VSEARCH_BUILD_DIR", pathlib.Path(__file__).resolve().parents[2] / "build"))
sys.path.insert(0, str(BUILD_DIR))


def write_fvecs(path, x):
    """Each row: int32 dim, then dim float32 values (the TEXMEX format the C++ reader expects)."""
    x = np.asarray(x, dtype=np.float32)
    rows = np.empty((x.shape[0], x.shape[1] + 1), dtype=np.float32)
    rows[:, 0] = np.array([x.shape[1]], dtype=np.int32).view(np.float32)[0]
    rows[:, 1:] = x
    rows.tofile(path)


def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    dim = int(raw[0])
    return raw.reshape(-1, dim + 1)[:, 1:].copy().view(dtype)


@pytest.fixture
def reference(tmp_path):
    """reference(base, queries, metric, m, ef_construction, seed, k, ef) -> (ids, distances) from the C++ index."""
    tool = BUILD_DIR / "vsearch_reference"
    if not tool.exists():
        pytest.skip(f"{tool} not built (configure with -DVSEARCH_BUILD_PYTHON=ON)")

    def run(base, queries, metric, m, ef_construction, seed, k, ef):
        write_fvecs(tmp_path / "base.fvecs", base)
        write_fvecs(tmp_path / "queries.fvecs", queries)
        out = tmp_path / "ref"
        subprocess.run(
            [str(tool), str(tmp_path / "base.fvecs"), str(tmp_path / "queries.fvecs"), str(out), metric, str(m),
             str(ef_construction), str(seed), str(k), str(ef)],
            check=True,
        )
        ids = read_vecs(f"{out}.ids.ivecs", np.int32).astype(np.int64)
        dist = read_vecs(f"{out}.dist.fvecs", np.float32)
        return ids, dist

    return run
