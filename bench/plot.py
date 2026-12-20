#!/usr/bin/env python3
"""Recall-vs-QPS plot from a bench/compare.py results folder.

    python bench/plot.py docs/results/compare-siftsmall [--out docs/compare-siftsmall.png]

One curve per library, one point per efSearch; vertical bars span the min-max QPS over runs. QPS is on a log
axis (it spans more than 10x and ratios are what matter); up and to the right is better. The subtitle carries the
dataset, settings, runs and environment, so the image is never read without them.
"""
import argparse
import csv
import json
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# Colour follows the library, never its position in the file (categorical slots 1-3 of the dataviz reference
# palette; validated as a set of three on a light surface). Labels and text stay in text colours.
# Only slots 1-3 pass the validator when every pair of curves can meet (they cross): slot 4 (yellow) against
# hnswlib's orange is normal-vision dE 12.4 < 15, and slots 5-8 each fail against blue or orange. Four libraries,
# never more than three per chart: FAISS and hnswlib-nonative share slot 3, and figure() refuses a chart that
# would show both (facet instead).
STYLE = {
    "vsearch": {"color": "#257de0", "label": "vsearch (this project)", "short": "vsearch"},
    "hnswlib": {"color": "#f47230", "label": "hnswlib 0.8.0 (-march=native)", "short": "hnswlib"},
    "hnswlib-nonative": {"color": "#00b894", "label": "hnswlib 0.8.0 (no -march=native)", "short": "hnswlib, no AVX"},
    "faiss": {"color": "#00b894", "label": "FAISS 1.16.1 IndexHNSWFlat", "short": "FAISS"},
}
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def series_style(library):
    if library not in STYLE:
        raise ValueError(f"no fixed colour for library {library!r}: add it to STYLE")
    return STYLE[library]


def read_summary(folder):
    with open(pathlib.Path(folder) / "summary.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    series = {}
    for r in rows:
        series.setdefault(r["library"], []).append(
            {k: float(r[k]) for k in ("ef", "recall", "qps_median", "qps_min", "qps_max")})
    for points in series.values():
        points.sort(key=lambda p: p["ef"])
    return series


def subtitle(folder):
    folder = pathlib.Path(folder)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    env = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    where = "WSL2 " if env.get("wsl") else ""
    threads, build_threads = cfg.get("threads", 1), cfg.get("build_threads", cfg.get("threads", 1))
    how = ("one thread" if threads == build_threads == 1 else
           f"search on {threads} thread{'s' if threads > 1 else ''}, build on {build_threads} threads")
    return (f"{pathlib.Path(cfg['dataset']).name}, k={cfg['k']}, M={cfg['m']}, efConstruction={cfg['ef_construction']}, "
            f"{how},\nmedian of {cfg['runs']} interleaved runs (bars: min-max); "
            f"{env.get('cpu')}, {where}{env.get('os')}, {env.get('compiler')}, commit {str(env.get('git_commit'))[:7]}")


def figure(folder):
    """The figure, not yet saved (tests inspect it)."""
    series = read_summary(folder)
    colours = [series_style(lib)["color"] for lib in series]
    if len(set(colours)) < len(colours):
        raise ValueError(f"two libraries would share a colour in one chart: {sorted(series)}; facet instead")
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for library in [lib for lib in STYLE if lib in series] + [lib for lib in series if lib not in STYLE]:
        style, points = series_style(library), series[library]
        x = [p["recall"] for p in points]
        y = [p["qps_median"] for p in points]
        low = [p["qps_median"] - p["qps_min"] for p in points]
        high = [p["qps_max"] - p["qps_median"] for p in points]
        ax.errorbar(x, y, yerr=[low, high], fmt="none", ecolor=style["color"], elinewidth=1, capsize=0, zorder=2)
        ax.plot(x, y, color=style["color"], linewidth=2, solid_joinstyle="round", solid_capstyle="round",
                marker="o", markersize=7, markerfacecolor=style["color"], markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=style["label"], zorder=3)
        if library == "vsearch":  # efSearch values on one curve only: enough to read the sweep
            for i, p in enumerate(points):
                # Below-left keeps a label off the segment leaving its point (the curve falls to the right); the
                # first point's left is taken by the name, and a point just before a near-vertical drop has room
                # only on its right.
                squeezed = 0 < i < len(points) - 1 and all(
                    abs(points[j]["recall"] - p["recall"]) < 0.003 for j in (i - 1, i + 1))
                right = i == 0 or squeezed
                ax.annotate(f"ef {p['ef']:.0f}", (p["recall"], p["qps_median"]), xytext=(5 if right else -5, -10),
                            textcoords="offset points", ha="left" if right else "right", fontsize=7, color=TEXT_2)

    ax.set_yscale("log")
    lowest = min(p["qps_min"] for pts in series.values() for p in pts)
    highest = max(p["qps_max"] for pts in series.values() for p in pts)
    ax.set_ylim(lowest / 1.25, nice_top(highest))  # a labelled tick just above the top point
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    left = min(p["recall"] for pts in series.values() for p in pts)
    ax.set_xlim(left - 0.045, 1.004)  # room on the left for the direct labels
    ax.set_xlabel("recall@10  (higher is better)", color=TEXT, fontsize=9.5)
    ax.set_ylabel("queries per second, log scale  (higher is better)", color=TEXT, fontsize=9.5)
    ax.grid(True, which="major", color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper right")
    title = ("Recall vs speed: vsearch, hnswlib and FAISS on the same data and settings" if "faiss" in series
             else "Recall vs speed: vsearch and hnswlib on the same data and settings")
    fig.suptitle(title, x=0.02, ha="left",
                 fontsize=11.5, color=TEXT)
    ax.set_title(subtitle(folder), loc="left", fontsize=7.5, color=TEXT_2)
    fig.tight_layout()
    direct_labels(fig, ax, series)
    return fig


def nice_top(value):
    """The first 1-2-5 step (a labelled tick) above value * 1.1."""
    decade = 10 ** math.floor(math.log10(value * 1.1))
    return next(decade * m for m in (1, 2, 5, 10) if decade * m >= value * 1.1)


def direct_labels(fig, ax, series, gap_pt=11.0):
    """Short names at each curve's low-recall end, in the text colour. Curves often start at almost the same
    QPS, so labels are pushed apart vertically (at least gap_pt) instead of overprinting each other."""
    bottom, top = (math.log10(v) for v in ax.get_ylim())
    height_pt = ax.get_window_extent().height * 72 / fig.dpi
    wanted = []
    for library, points in series.items():
        first = points[0]
        y_pt = (math.log10(first["qps_median"]) - bottom) / (top - bottom) * height_pt
        wanted.append([y_pt, library, first])
    wanted.sort()
    placed = []
    for y_pt, library, first in wanted:  # bottom up: each at least gap_pt above the previous
        y_new = max(y_pt, placed[-1][0] + gap_pt) if placed else y_pt
        placed.append((y_new, library, first, y_pt))
    shift = max(0.0, placed[-1][0] - height_pt + 6) if placed else 0.0  # keep the top label inside
    for y_new, library, first, y_pt in placed:
        ax.annotate(series_style(library)["short"], (first["recall"], first["qps_median"]),
                    xytext=(-8, y_new - shift - y_pt), textcoords="offset points", ha="right", va="center",
                    fontsize=8.5, color=TEXT)


def plot(folder, out):
    fig = figure(folder)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return pathlib.Path(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", help="a bench/compare.py results folder (summary.csv, config.json, environment.json)")
    parser.add_argument("--out", default="docs/compare-siftsmall.png")
    args = parser.parse_args(argv)
    print(plot(args.results, args.out))


if __name__ == "__main__":
    main()
