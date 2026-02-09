"""
Visualization helpers for causal tracing results.

Four chart types:
    1. plot_comparison   — overlay line charts (the classic causal-trace view)
    2. plot_patching_flow — annotated diagram showing how patching works
    3. plot_heatmap      — layer x model heatmap of restoration scores
    4. plot_peak_bars    — bar chart comparing peak layers & magnitudes
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns


# ---------------------------------------------------------------------------
# Shared styling
# ---------------------------------------------------------------------------
_PALETTE = sns.color_palette("deep")


def _save(fig, path: Optional[str | Path]):
    if path:
        fig.savefig(str(path), dpi=180, bbox_inches="tight")
        print(f"Saved -> {path}")


# ---------------------------------------------------------------------------
# 1.  Comparison line chart
# ---------------------------------------------------------------------------

def plot_comparison(
    results: dict,
    curve: str = "mask_patch",
    title: str = "Causal Trace: Probability Restoration by Layer",
    ylabel: str = "Avg Prob Restoration (patched − corrupt)",
    save_path: Optional[str | Path] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Classic overlay line chart — one line per model."""
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(11, 5))
    else:
        fig = ax.figure

    for i, (name, data) in enumerate(results.items()):
        scores = data[curve] if isinstance(data, dict) else getattr(data, curve)
        ax.plot(scores, label=name, marker="o", markersize=4,
                linewidth=2, color=_PALETTE[i % len(_PALETTE)])
        peak_idx = int(np.argmax(scores))
        ax.annotate(
            f"peak L{peak_idx}",
            xy=(peak_idx, scores[peak_idx]),
            xytext=(peak_idx + 1, scores[peak_idx] * 1.15 + 1e-6),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color=_PALETTE[i % len(_PALETTE)]),
            color=_PALETTE[i % len(_PALETTE)],
        )

    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.set_xlabel("Layer Index  (early → late)")
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="grey", lw=0.8, ls="--")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.25)
    sns.despine(ax=ax)

    if own_fig:
        fig.tight_layout()
        _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 2.  Patching-flow diagram
# ---------------------------------------------------------------------------

def plot_patching_flow(
    num_layers: int = 22,
    highlighted_layer: int = 18,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Annotated diagram that explains how activation patching works.

    Shows two vertical stacks (clean run / corrupt run) with an arrow
    at the highlighted layer showing the patch injection.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(-1, 11)
    ax.set_ylim(-1, num_layers + 2)
    ax.axis("off")

    box_h = 0.7
    box_w = 3.0
    x_clean = 1.0
    x_corrupt = 7.0

    ax.text(x_clean + box_w / 2, num_layers + 1, "Clean Run",
            ha="center", fontsize=12, fontweight="bold", color=_PALETTE[0])
    ax.text(x_corrupt + box_w / 2, num_layers + 1, "Corrupt Run",
            ha="center", fontsize=12, fontweight="bold", color=_PALETTE[3])

    for i in range(num_layers):
        y = num_layers - 1 - i
        is_hl = i == highlighted_layer

        # Clean side
        c_color = _PALETTE[0] if not is_hl else _PALETTE[2]
        c_alpha = 0.25 if not is_hl else 0.7
        ax.add_patch(mpatches.FancyBboxPatch(
            (x_clean, y), box_w, box_h, boxstyle="round,pad=0.08",
            facecolor=c_color, alpha=c_alpha, edgecolor="k", lw=0.6,
        ))
        ax.text(x_clean + box_w / 2, y + box_h / 2, f"L{i} MLP",
                ha="center", va="center", fontsize=7)

        # Corrupt side
        r_color = _PALETTE[3] if not is_hl else _PALETTE[2]
        r_alpha = 0.25 if not is_hl else 0.7
        ax.add_patch(mpatches.FancyBboxPatch(
            (x_corrupt, y), box_w, box_h, boxstyle="round,pad=0.08",
            facecolor=r_color, alpha=r_alpha, edgecolor="k", lw=0.6,
        ))
        ax.text(x_corrupt + box_w / 2, y + box_h / 2, f"L{i} MLP",
                ha="center", va="center", fontsize=7)

        # Arrow at highlighted layer
        if is_hl:
            ax.annotate(
                "", xy=(x_corrupt, y + box_h / 2),
                xytext=(x_clean + box_w, y + box_h / 2),
                arrowprops=dict(
                    arrowstyle="-|>", color=_PALETTE[2], lw=2.5,
                    connectionstyle="arc3,rad=0.15",
                ),
            )
            ax.text(
                (x_clean + box_w + x_corrupt) / 2,
                y + box_h / 2 + 0.55,
                f"Patch L{i} activations",
                ha="center", fontsize=9, fontweight="bold",
                color=_PALETTE[2],
            )

    ax.set_title(
        "How Activation Patching Works",
        fontsize=14, fontweight="bold", y=1.02,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.02)
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 3.  Heatmap
# ---------------------------------------------------------------------------

def plot_heatmap(
    results: dict,
    curve: str = "mask_patch",
    title: str = "Restoration Heatmap (mask-patch)",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Layer × Model heatmap showing activation patching scores."""
    names = list(results.keys())
    data_arrays = []
    for name in names:
        d = results[name]
        scores = d[curve] if isinstance(d, dict) else getattr(d, curve)
        data_arrays.append(scores)

    matrix = np.array(data_arrays)
    num_layers = matrix.shape[1]

    fig, ax = plt.subplots(figsize=(max(12, num_layers * 0.5), 2 + len(names)))
    sns.heatmap(
        matrix,
        annot=False,
        fmt=".2e",
        xticklabels=[str(i) for i in range(num_layers)],
        yticklabels=names,
        cmap="YlOrRd",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Layer")
    ax.set_title(title, fontweight="bold", fontsize=13)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# 4.  Peak-layer bar chart
# ---------------------------------------------------------------------------

def plot_peak_bars(
    results: dict,
    curves: list[str] | None = None,
    title: str = "Peak Restoration Layer & Magnitude",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Grouped bar chart comparing peak layers and magnitudes."""
    if curves is None:
        curves = ["mask_patch", "context_patch"]

    names = list(results.keys())
    x = np.arange(len(names))
    bar_w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ci, curve in enumerate(curves):
        peaks = []
        vals = []
        for name in names:
            d = results[name]
            scores = d[curve] if isinstance(d, dict) else getattr(d, curve)
            idx = int(np.argmax(scores))
            peaks.append(idx)
            vals.append(scores[idx])

        color = _PALETTE[ci]
        axes[0].bar(x + ci * bar_w, peaks, bar_w, label=curve, color=color, alpha=0.8)
        axes[1].bar(x + ci * bar_w, vals, bar_w, label=curve, color=color, alpha=0.8)

    axes[0].set_ylabel("Peak Layer Index")
    axes[0].set_title("Where is the peak?")
    axes[0].set_xticks(x + bar_w / 2)
    axes[0].set_xticklabels(names)
    axes[0].legend()

    axes[1].set_ylabel("Peak Magnitude")
    axes[1].set_title("How strong is the peak?")
    axes[1].set_xticks(x + bar_w / 2)
    axes[1].set_xticklabels(names)
    axes[1].legend()

    fig.suptitle(title, fontweight="bold", fontsize=14)
    for a in axes:
        sns.despine(ax=a)
        a.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, save_path)
    return fig
