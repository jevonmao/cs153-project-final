#!/usr/bin/env python3
"""Generate the two headline bar charts for the project landing page.

Outputs:
    website/public/plots/accuracy_bar.png   — Track A leaderboard
    website/public/plots/bb100_bar.png      — Track B self-play results

Both pull numbers from EXPERIMENT_LOG.md by hand; the data is small and
churns rarely, so a hard-coded constant keeps the script independent
of the log's exact line formatting.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "website" / "public" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

# Match the website's design tokens
INK     = "#0b0d12"
PAPER   = "#fafaf7"
ACCENT  = "#b91c1c"
MUTED   = "#6b7280"
RULE    = "#e6e3da"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans", "Arial"],
    "axes.edgecolor":  INK,
    "axes.labelcolor": INK,
    "xtick.color":     INK,
    "ytick.color":     INK,
    "text.color":      INK,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Chart 1: Track A accuracy bar
# ---------------------------------------------------------------------------

def make_accuracy_bar() -> None:
    rows = [
        ("base Llama-3.1-8B",            28.75, MUTED),
        ("PokerBench-8B",                30.63, MUTED),
        ("PokerLlama-2 (postflop)",      55.82, MUTED),
        ("PokerLlama-1",                 61.62, MUTED),
        ("PokerLlama-4 (this work)",     83.96, ACCENT),
    ]
    labels = [r[0] for r in rows]
    vals   = [r[1] for r in rows]
    cols   = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=180)
    y = np.arange(len(rows))
    bars = ax.barh(y, vals, color=cols, edgecolor="none", height=0.62)

    for bar, v in zip(bars, vals):
        ax.text(v + 0.8, bar.get_y() + bar.get_height()/2,
                f"{v:.2f}%", va="center", ha="left",
                fontsize=11, color=INK, fontweight="600")

    ax.set_yticks(y, labels, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Top-1 action-type accuracy on HoldemEval-31k", fontsize=10, color=MUTED)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9)
    ax.grid(axis="x", color=RULE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_facecolor(PAPER)
    fig.patch.set_facecolor(PAPER)

    plt.tight_layout()
    out = OUT / "accuracy_bar.png"
    fig.savefig(out, dpi=180, facecolor=PAPER)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Chart 2: Track B bb/100 bar with CI whiskers
# ---------------------------------------------------------------------------

def make_bb100_bar() -> None:
    # opponent, bb/100, CI lo, CI hi  (lo / hi as ABS from bar tip, for matplotlib errorbar)
    rows = [
        ("rule:fold",                          74.00,    1.0,    1.0),
        ("rule:allin",                        448.28,  171.3,  171.3),
        ("rule:random",                       166.49,  103.5,  103.5),
        ("PokerBench-8B",                     -21.39,   14.4,   14.4),
        ("base Llama-3.1-8B",                 -39.61,   12.7,   12.7),
        ("PokerBench-8B (+ equil. chart)",    -28.84,   19.5,   19.5),
    ]
    labels = [r[0] for r in rows]
    vals   = [r[1] for r in rows]
    err_lo = [r[2] for r in rows]
    err_hi = [r[3] for r in rows]
    cols   = [ACCENT if v < 0 else INK for v in vals]

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=180)
    y = np.arange(len(rows))
    bars = ax.barh(y, vals, color=cols, edgecolor="none", height=0.58)
    ax.errorbar(vals, y, xerr=[err_lo, err_hi], fmt="none",
                ecolor=MUTED, elinewidth=1.3, capsize=4)

    for bar, v in zip(bars, vals):
        offset = 12 if v >= 0 else -12
        ax.text(v + offset, bar.get_y() + bar.get_height()/2,
                f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right",
                fontsize=10.5, color=INK, fontweight="600")

    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(y, labels, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("PokerLlama-4 bb/100 (positive = winning)  ·  whiskers = 95% CI", fontsize=10, color=MUTED)
    ax.grid(axis="x", color=RULE, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_facecolor(PAPER)
    fig.patch.set_facecolor(PAPER)

    # Sectional dividers — visually separate rule opponents from trained opponents
    ax.axhline(2.5, color=RULE, linewidth=1, linestyle="--")
    ax.text(ax.get_xlim()[1] * 0.98, 1.0,  "rule-based",
            ha="right", va="center", fontsize=9, color=MUTED, alpha=0.8, style="italic")
    ax.text(ax.get_xlim()[1] * 0.98, 4.5,  "trained 8B opponents",
            ha="right", va="center", fontsize=9, color=MUTED, alpha=0.8, style="italic")

    plt.tight_layout()
    out = OUT / "bb100_bar.png"
    fig.savefig(out, dpi=180, facecolor=PAPER)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    make_accuracy_bar()
    make_bb100_bar()
