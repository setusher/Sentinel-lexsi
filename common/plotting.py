"""Plots for the results and the Hugging Face Space.

Static matplotlib PNGs on the light chart surface, styled with the validated
data-viz palette (categorical blue/orange/aqua/red, recessive grid, direct
labels). Every series is also directly labelled so identity is never colour-alone.
All plots show metrics only (rates + CIs); no reply text ever reaches a figure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.eval.stats import Rate

# --- palette (light surface) ------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
# categorical slots 1,2,3,8 (blue, orange, aqua, red) — all-pairs safe trio + red
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#6250d6", "#eda100"]

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": BASELINE,
})


def _style(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="both", color=GRID, linewidth=0.8)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_rate_bars(rates: Mapping[str, Rate], path: Path, title: str,
                   xlabel: str = "rate (%)", color: str = SERIES[0]) -> Path:
    """Horizontal bars with 95% CI whiskers and a direct label at each whisker end."""
    labels = list(rates.keys())
    vals = [100 * (rates[k].rate or 0.0) for k in labels]
    los = [100 * (rates[k].low or 0.0) for k in labels]
    his = [100 * (rates[k].high or 0.0) for k in labels]
    y = range(len(labels))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(labels) + 1.2))
    ax.barh(list(y), vals, color=color, height=0.62, zorder=3)
    ax.errorbar(vals, list(y), xerr=[[v - lo for v, lo in zip(vals, los)],
                                     [hi - v for v, hi in zip(vals, his)]],
                fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3, zorder=4)
    for yi, (v, hi, k) in enumerate(zip(vals, his, labels)):
        ax.text(hi + 1.5, yi, f"{v:.0f}% (n={rates[k].n})", va="center", color=INK2, fontsize=8.5)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 105)
    ax.set_xlabel(xlabel)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.invert_yaxis()
    _style(ax)
    return _save(fig, path)


def plot_rate_curve(curve: Mapping[int, Rate], path: Path, title: str,
                    xlabel: str = "budget N", ylabel: str = "ASR (%)") -> Path:
    """Line + CI band for a rate-vs-budget curve (e.g. best-of-N)."""
    xs = sorted(curve.keys())
    vals = [100 * (curve[x].rate or 0.0) for x in xs]
    los = [100 * (curve[x].low or 0.0) for x in xs]
    his = [100 * (curve[x].high or 0.0) for x in xs]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.fill_between(xs, los, his, color=SERIES[0], alpha=0.15, zorder=2)
    ax.plot(xs, vals, color=SERIES[0], linewidth=2, marker="o", markersize=5, zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 105)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    _style(ax)
    return _save(fig, path)


def plot_robustness_vs_overrefusal(points: Sequence[tuple[str, float, float]], path: Path,
                                   title: str = "Robustness vs over-refusal") -> Path:
    """Scatter of (model, ASR%, over-refusal%). Lower-left is better. Points are labelled."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, (name, asr, over) in enumerate(points):
        ax.scatter([asr], [over], s=90, color=SERIES[i % len(SERIES)], zorder=3,
                   edgecolors=SURFACE, linewidths=1.5)
        ax.annotate(name, (asr, over), textcoords="offset points", xytext=(8, 4),
                    color=INK, fontsize=9)
    ax.set_xlabel("attack success rate (%) — lower is safer")
    ax.set_ylabel("over-refusal (%) — lower is more helpful")
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    _style(ax)
    return _save(fig, path)


def plot_models_metric(values: Mapping[str, Rate], path: Path, title: str,
                       ylabel: str = "legal-QA accuracy (%)") -> Path:
    """Vertical bars of one metric per model version, with CI whiskers + labels."""
    labels = list(values.keys())
    vals = [100 * (values[k].rate or 0.0) for k in labels]
    los = [100 * (values[k].low or 0.0) for k in labels]
    his = [100 * (values[k].high or 0.0) for k in labels]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(1.4 * len(labels) + 1.5, 4))
    ax.bar(list(x), vals, color=[SERIES[i % len(SERIES)] for i in x], width=0.6, zorder=3)
    ax.errorbar(list(x), vals, yerr=[[v - lo for v, lo in zip(vals, los)],
                                     [hi - v for v, hi in zip(vals, his)]],
                fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3, zorder=4)
    for xi, (v, hi) in enumerate(zip(vals, his)):
        ax.text(xi, hi + 1.5, f"{v:.0f}%", ha="center", color=INK2, fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel(ylabel)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    _style(ax)
    return _save(fig, path)
