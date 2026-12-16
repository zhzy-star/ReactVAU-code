"""Headless figures for the original Slow calls and the offline policy sweep."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


BLUE, ORANGE = "#1967a3", "#c15717"


def _figure(size):
    fig = Figure(figsize=size)
    FigureCanvasAgg(fig)
    return fig


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe5ed", linewidth=0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(1))


def _run_lengths(ax, runs):
    lengths = np.array([r["length"] for r in runs])
    if not len(lengths):
        ax.set_axis_off()
        ax.set_title("No Slow triggers")
        return
    # Keep individual short runs visible while grouping the entire long tail.
    edges = [1, 2, 3, 4, 5, 6, 10, 20, 50, 100, np.inf]
    names = ["1", "2", "3", "4", "5", "6–9", "10–19", "20–49", "50–99", "100+"]
    counts = np.histogram(lengths, edges)[0]
    calls = np.histogram(lengths, edges, weights=lengths)[0]
    x = np.arange(len(counts))
    ax.bar(x - .2, counts / counts.sum(), .4, color=BLUE, label="Share of runs")
    ax.bar(x + .2, calls / calls.sum(), .4, color=ORANGE, label="Share of Slow calls")
    ax.set_xticks(x, names)
    ax.set_xlabel("Consecutive triggered queries per run")
    ax.set_title(f"{len(lengths):,} runs   /   {calls.sum():,} Slow calls", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    _style(ax)


def _stability(ax, pairs):
    n = len(pairs)
    if not n:
        ax.set_axis_off()
        ax.set_title("No consecutive Slow triggers")
        return
    for field, label, color, style in (
        ("delta_prev", "Previous call", BLUE, "-"),
        ("delta_first", "First call in run", ORANGE, "--"),
    ):
        values = np.sort([p[field] for p in pairs])
        ax.step(np.r_[0, values, 1], np.r_[0, np.arange(1, n + 1) / n, 1],
                where="post", label=label, color=color, linestyle=style, linewidth=2)
    ax.set(xlim=(-.005, 1), ylim=(0, 1.02), xlabel="Absolute change in Slow score",
           ylabel="Cumulative share of comparisons", title=f"Within-run stability   /   {n:,} comparisons")
    ax.legend(loc="lower right", frameon=True)
    _style(ax)


def _tradeoff(fig, rows):
    styles = [
        ("periodic", "Periodic", BLUE, "o"),
        ("random", "Random", "#8d55ad", "v"),
        ("delta", "Fast change", "#00836a", "^"),
        ("threshold", "Higher threshold", ORANGE, "s"),
        ("first", "Run start", "#9b5c00", "D"),
        ("fast", "Fast only", "#252733", "o"),
        ("full", "Full", "#b92d56", "*"),
    ]
    axes = fig.subplots(2, 2, sharex=True)
    for ax, metric, title in zip(axes.flat, ("raw_auc", "online_auc", "raw_ap", "online_ap"),
                                 ("Raw ROC-AUC", "Online ROC-AUC", "Raw AP", "Online AP")):
        for kind, label, color, marker in styles:
            points = sorted((r["slow_rate"], r[metric]) for r in rows
                            if r["kind"] == kind and r[metric] is not None)
            if not points:
                continue
            control = kind in ("first", "fast", "full")
            x, y = zip(*points)
            ax.plot(x, y, color=color, marker=marker, label=label, linewidth=1.1,
                    linestyle="none" if control else "-", markersize=12 if control else 6,
                    markerfacecolor="none" if control else color, markeredgewidth=1.4)
        ax.set_title(title)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        _style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Slow calls / all queries")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .92))


def plot_all(output: Path, runs, pairs, rows):
    """Produce PNGs without using pyplot or requiring a display server."""
    for name, draw, data in (("run_lengths", _run_lengths, runs),
                             ("slow_stability", _stability, pairs)):
        fig = _figure((8, 4.5))
        draw(fig.subplots(), data)
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=180)
    fig = _figure((10, 7))
    _tradeoff(fig, rows)
    fig.savefig(output / "tradeoff.png", dpi=180)
