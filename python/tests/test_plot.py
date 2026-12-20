"""bench/plot.py: draws from a results folder, keeps each library's colour fixed, and puts the settings and the
environment on the image."""

import json
import sys

import pytest

from conftest import REPO

pytest.importorskip("matplotlib")
sys.path.insert(0, str(REPO / "bench"))
import compare  # noqa: E402
import plot  # noqa: E402


@pytest.fixture
def results(tmp_path):
    rows = []
    for library, scale in (("hnswlib", 3.0), ("vsearch", 1.0)):  # hnswlib first in the file on purpose
        for ef, recall, qps in ((40, 0.99, 8000), (10, 0.93, 20000), (160, 1.0, 3000)):  # not in ef order
            rows.append({"library": library, "ef": ef, "recall": recall, "qps_median": qps * scale,
                         "qps_min": qps * scale * 0.9, "qps_max": qps * scale * 1.1, "build_s_median": 1.0,
                         "build_s_min": 1.0, "build_s_max": 1.0, "runs": 3})
    compare.write_csv(tmp_path / "summary.csv", compare.SUMMARY_FIELDS, rows)
    (tmp_path / "config.json").write_text(json.dumps({"dataset": "data/siftsmall/siftsmall", "k": 10, "m": 16,
                                                      "ef_construction": 200, "runs": 3}))
    (tmp_path / "environment.json").write_text(json.dumps({"cpu": "Test CPU 9000", "wsl": True, "os": "Ubuntu",
                                                           "compiler": "g++ 15", "git_commit": "abcdef123456"}))
    return tmp_path


def test_plot_writes_a_png(results, tmp_path):
    out = plot.plot(results, tmp_path / "p.png")
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 10_000


def test_colour_follows_the_library_not_its_order(results):
    series = plot.read_summary(results)
    assert list(series) == ["hnswlib", "vsearch"]  # file order
    assert plot.series_style("vsearch")["color"] == "#257de0"  # slot 1 regardless of order
    assert plot.series_style("hnswlib")["color"] == "#f47230"
    with pytest.raises(ValueError):
        plot.series_style("annoy")  # a new library needs a fixed colour, never a generated one


def test_points_are_sorted_by_ef_with_their_ranges(results):
    v = plot.read_summary(results)["vsearch"]
    assert [p["ef"] for p in v] == [10, 40, 160]
    assert all(p["qps_min"] <= p["qps_median"] <= p["qps_max"] for p in v)


def test_subtitle_carries_settings_and_environment(results):
    text = plot.subtitle(results)
    for needle in ("siftsmall", "M=16", "efConstruction=200", "3 interleaved runs", "Test CPU 9000", "WSL2",
                   "abcdef1"):
        assert needle in text, needle


def test_the_drawn_figure(results):
    fig = plot.figure(results)
    ax = fig.axes[0]
    assert ax.get_yscale() == "log"
    lines = {line.get_label(): line for line in ax.lines}
    for library in ("vsearch", "hnswlib"):
        line = lines[plot.STYLE[library]["label"]]
        assert line.get_color() == plot.STYLE[library]["color"]  # the drawn colour is the library's own
        assert list(line.get_xdata()) == [0.93, 0.99, 1.0]  # points in ef order
    assert len(ax.collections) >= 2  # one set of min-max bars per library
    assert ax.get_ylim()[1] >= 60000  # the top point (hnswlib, ef 10) is inside the plot


def test_a_chart_never_shows_two_libraries_in_one_colour(results):
    # FAISS and hnswlib-nonative share slot 3 (only slots 1-3 pass all-pairs); one chart may hold only one of them.
    rows = []
    for library in ("vsearch", "faiss", "hnswlib-nonative"):
        rows.append({"library": library, "ef": 10, "recall": 0.9, "qps_median": 1000, "qps_min": 900,
                     "qps_max": 1100, "build_s_median": 1.0, "build_s_min": 1.0, "build_s_max": 1.0, "runs": 1})
    compare.write_csv(results / "summary.csv", compare.SUMMARY_FIELDS, rows)
    with pytest.raises(ValueError, match="share a colour"):
        plot.figure(results)


def test_subtitle_names_the_threads_when_not_one(results):
    cfg = json.loads((results / "config.json").read_text())
    cfg.update(threads=16, build_threads=16)
    (results / "config.json").write_text(json.dumps(cfg))
    assert "search on 16 threads, build on 16 threads" in plot.subtitle(results)


def test_direct_labels_never_overprint_even_when_curves_start_together(results):
    rows = []
    for library in ("vsearch", "hnswlib", "faiss"):  # all three start at exactly the same point
        for ef, recall, qps in ((10, 0.9, 10000), (80, 0.99, 2000)):
            rows.append({"library": library, "ef": ef, "recall": recall, "qps_median": qps, "qps_min": qps,
                         "qps_max": qps, "build_s_median": 1.0, "build_s_min": 1.0, "build_s_max": 1.0, "runs": 1})
    compare.write_csv(results / "summary.csv", compare.SUMMARY_FIELDS, rows)
    fig = plot.figure(results)
    names = {plot.STYLE[lib]["short"] for lib in ("vsearch", "hnswlib", "faiss")}
    offsets = sorted(t.xyann[1] for t in fig.axes[0].texts if t.get_text() in names)
    assert len(offsets) == 3
    assert all(b - a >= 11.0 - 1e-9 for a, b in zip(offsets, offsets[1:]))  # at least 11 pt apart


def test_axis_top_is_the_next_1_2_5_step():
    assert plot.nice_top(66000) == 100000
    assert plot.nice_top(117000) == 200000
    assert plot.nice_top(16000) == 20000
