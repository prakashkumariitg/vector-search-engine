"""examples/demo.py: it runs end to end, and its self-checks fail when a claim is false (so the video can't lie)."""

import sys

import numpy as np
import pytest

from conftest import REPO, write_fvecs

sys.path.insert(0, str(REPO / "examples"))
demo = pytest.importorskip("demo")  # needs the built vsearch module, as the other binding tests do


def clustered(rng, n, dim, centres=20):
    c = rng.normal(0, 10, (centres, dim))
    return (c[rng.integers(0, centres, n)] + rng.normal(0, 1, (n, dim))).astype(np.float32)


def test_the_demo_runs_and_every_claim_holds(tmp_path, capsys):
    rng = np.random.default_rng(7)
    write_fvecs(tmp_path / "base.fvecs", clustered(rng, 3000, 16))
    write_fvecs(tmp_path / "query.fvecs", clustered(rng, 40, 16))
    assert demo.main(["--base", str(tmp_path / "base.fvecs"), "--query", str(tmp_path / "query.fvecs")]) == 0
    out = capsys.readouterr().out
    assert "deleted ids returned: 0;" in out
    assert "answers identical to one thread: True" in out
    assert "save with deletions refused: True; saved and loaded: answers identical: True; " in out
    assert "load rejected: True" in out
    assert "every claim checked" in out and "FAILED" not in out


def test_missing_data_says_how_to_get_it(tmp_path, capsys):
    assert demo.main(["--base", str(tmp_path / "none.fvecs")]) == 2
    assert "download_siftsmall.sh" in capsys.readouterr().out


def test_deleted_returned_counts_deleted_ids_only():
    ids = np.array([[1, 2, -1], [3, 4, 5]])
    assert demo.deleted_returned(ids, {2, 5, 9}) == 2
    assert demo.deleted_returned(ids, set()) == 0


def test_same_answers_compares_ids_and_distances():
    a = (np.array([[1, 2]]), np.array([[0.5, 1.0]], dtype=np.float32))
    assert demo.same_answers(a, (a[0].copy(), a[1].copy()))
    assert not demo.same_answers(a, (np.array([[2, 1]]), a[1]))
    assert not demo.same_answers(a, (a[0], np.nextafter(a[1], np.float32(2))))


def test_a_false_claim_fails_the_demo(capsys):
    d = demo.Demo()
    d.check(True, "holds")
    d.check(False, "a deleted id came back")
    assert d.failures == ["a deleted id came back"]
    assert "FAILED: a deleted id came back" in capsys.readouterr().out
