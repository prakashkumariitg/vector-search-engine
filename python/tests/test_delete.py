"""Tombstone deletes from Python (ADR 0033): removed ids never come back, len counts live vectors, save refuses."""
import numpy as np
import pytest

import vsearch


def test_removed_ids_are_never_returned_and_len_counts_live_vectors(tmp_path):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1000, 8)).astype(np.float32)
    index = vsearch.Index(8)
    index.add(np.arange(1000), x)
    gone = np.arange(0, 1000, 4)
    assert index.remove(gone) == len(gone)
    assert index.remove(np.array([0, 5000])) == 0  # already gone; never there
    assert len(index) == 750
    ids, _ = index.search(x[:200], k=10, ef=40)
    assert not np.isin(ids, gone).any()
    assert (ids >= 0).all()  # still k live results each
    with pytest.raises(RuntimeError):
        index.save(tmp_path / "x.vsidx")
    with pytest.raises(ValueError):
        index.remove(np.array([1.5]))
