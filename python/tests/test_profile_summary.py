"""bench/profile_summary.py: counters by subtraction and self time from folded stacks (ADR 0027)."""

import sys

import pytest

from conftest import REPO

sys.path.insert(0, str(REPO / "bench"))
import profile_summary as ps  # noqa: E402


def test_perf_csv_skips_comments_and_uncounted_events(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("# started on Wed\n\n"
                 "1000,,cycles:u,500,100.00,,\n"
                 "440,,instructions:u,500,100.00,0.44,insn per cycle\n"
                 "<not supported>,,ls_sw_pf_dc_fills.mem_io_local:u,0,100.00,,\n", encoding="utf-8")
    assert ps.read_perf_csv(f) == {"cycles": 1000.0, "instructions": 440.0}


def test_per_query_subtracts_the_shorter_run():
    a = {"cycles": 1_100_000.0, "instructions": 500_000.0, "only_a": 1.0}
    b = {"cycles": 100_000.0, "instructions": 60_000.0}
    per = ps.per_query(a, b, 1000)
    assert per == {"cycles": 1000.0, "instructions": 440.0}  # loading cancels; events in one run only are dropped
    assert ps.derived(per)["IPC"] == pytest.approx(0.44)
    with pytest.raises(ValueError):
        ps.per_query(a, b, 0)


def test_leaf_shares_only_inside_the_marker_and_charges_intrinsics_to_their_function():
    folded = [
        "main;vsearch::HnswIndex::search;search_layer;l2_squared_avx2 50",
        "main;vsearch::HnswIndex::search;search_layer;l2_squared_avx2;_mm256_mul_ps 10",
        "main;vsearch::HnswIndex::search;search_layer;first_visit 20",
        "main;vsearch::HnswIndex::search;search_layer 20",
        "main;vsearch::HnswIndex::load 100",  # outside search: not in the shares
        "",
    ]
    inside, rows = ps.leaf_shares(folded, "HnswIndex::search")
    assert inside == pytest.approx(100 / 200)
    assert rows == [("l2_squared_avx2", pytest.approx(0.6)), ("first_visit", pytest.approx(0.2)),
                    ("search_layer", pytest.approx(0.2))]


def test_leaf_shares_with_no_matching_stack():
    assert ps.leaf_shares(["main;load 5"], "HnswIndex::search") == (0.0, [])


def test_leaf_shares_all_needs_no_complete_stack_and_skips_loading():
    folded = [
        "main;vsearch::HnswIndex::search;search_layer;l2_squared_avx2 30",
        "_start;l2_squared_avx2;_mm256_mul_ps 30",  # a broken stack: search frames missing, still distance time
        "main;vsearch::HnswIndex::search;search_layer;first_visit 40",
        "main;vsearch::HnswIndex::load;read 500",  # loading the index: left out
        "main;vsearch::check_graph 100",
    ]
    assert ps.leaf_shares_all(folded) == [("l2_squared_avx2", pytest.approx(0.6)),
                                          ("first_visit", pytest.approx(0.4))]
    assert ps.leaf_shares_all(["main;vsearch::HnswIndex::load 5"]) == []


def test_library_counters_are_counted_only_while_the_worker_enables_them():
    import profile_libraries as pl

    cmd = pl.perf_command("cycles:u", "out.csv", "/x/ctl", "/x/ack", ["python", "w.py"])
    assert "--delay=-1" in cmd and "--control=fifo:/x/ctl,/x/ack" in cmd  # off until "enable"
    assert cmd[cmd.index("--") + 1:] == ["python", "w.py"]
    assert pl.per_query({"cycles": 5_000_000.0}, 5, 1000) == {"cycles": 1000.0}
