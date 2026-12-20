"""Finds the built module, the C++ tools and the data. Build first (scripts/setup_wsl.sh does), or set
VSEARCH_BUILD_DIR; VSEARCH_DATA_DIR overrides the data folder (default: the repo's data/)."""

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
BUILD_DIR = pathlib.Path(os.environ.get("VSEARCH_BUILD_DIR", REPO / "build"))
DATA_DIR = pathlib.Path(os.environ.get("VSEARCH_DATA_DIR", REPO / "data"))
sys.path.insert(0, str(BUILD_DIR))  # the compiled vsearch module
sys.path.insert(0, str(REPO / "python"))  # vsearch_tools

from vsearch_tools import read_fvecs, read_ivecs, write_fvecs  # noqa: E402


@pytest.fixture
def reference(tmp_path):
    """reference(base, queries, metric, m, ef_construction, seed, k, ef, save=None) -> (ids, distances) from the
    C++ index; with save, the C++ tool also saves its index to that path."""
    tool = BUILD_DIR / "vsearch_reference"
    if not tool.exists():
        pytest.skip(f"{tool} not built (configure with -DVSEARCH_BUILD_PYTHON=ON)")

    def run(base, queries, metric, m, ef_construction, seed, k, ef, save=None):
        write_fvecs(tmp_path / "base.fvecs", base)
        write_fvecs(tmp_path / "queries.fvecs", queries)
        out = tmp_path / "ref"
        args = [str(tool), str(tmp_path / "base.fvecs"), str(tmp_path / "queries.fvecs"), str(out), metric, str(m),
                str(ef_construction), str(seed), str(k), str(ef)]
        subprocess.run(args + ([str(save)] if save else []), check=True)
        ids = read_ivecs(f"{out}.ids.ivecs").astype(np.int64)
        dist = read_fvecs(f"{out}.dist.fvecs")
        return ids, dist

    return run
