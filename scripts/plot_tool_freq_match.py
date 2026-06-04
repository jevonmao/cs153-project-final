#!/usr/bin/env python3
"""Strict, frequency-based tool-improvement metric.

The argmax/action-class metric is too lenient: it scores only the model's most
likely action and ignores that the no-tool model puts *frequency* on actions
GTO plays 0% (e.g. flatting a 4-bet with hands that are 100% fold, or folding
for free vs a limp). This compares each policy's full per-hand action
distribution to GTO and penalizes off-range mass hard.

Ground truth = the GTO solver range chart (`gto_lookup.preflop`). Two policies:
  * NO TOOL    — the model's own sampled preflop frequencies
                 (logs/eval/range_charts_model/model_ranges.json, 20 samples/hand).
  * WITH TOOL  — the model delegates and plays the chart's frequencies
                 (= ground truth by construction → 100%).

Metrics, per hand class (combo-weighted over the 1326 combos), then per spot:
  * Frequency match = 1 − TVD(policy, GTO),  TVD = ½ Σ|p_a − q_a|  over
    {raise, call/check, fold}. 100% = identical distribution.
  * Off-range frequency = policy mass placed on actions GTO plays <1%
    (the "calling hands that should be 100% fold" error) — lower is better.

Output: grouped bar chart → tool_freq_match.png.

Usage:
    python scripts/plot_tool_freq_match.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from gto_lookup.preflop import PreflopGto  # noqa: E402
from scripts.plot_preflop_ranges import cell_freqs, combos_for_cell, _RANKS  # noqa: E402

_SPOTS = ["SB_FIRST_ACTION", "BB_VS_SB_RAISE", "SB_VS_BB_3BET",
          "BB_VS_SB_4BET", "BB_VS_SB_LIMP"]
_SHORT = {"SB_FIRST_ACTION": "SB open", "BB_VS_SB_RAISE": "BB vs open",
          "SB_VS_BB_3BET": "SB vs 3bet", "BB_VS_SB_4BET": "BB vs 4bet",
          "BB_VS_SB_LIMP": "BB vs limp"}
_MERGED = _ROOT / "logs/eval/range_charts_model/model_ranges.json"

_NO_TOOL_C = "#e8843a"
_WITH_TOOL_C = "#16a085"
_OFF_C = "#e8333a"
_EPS = 0.01


def cell_label(r: int, c: int) -> str:
    hi, lo = _RANKS[min(r, c)], _RANKS[max(r, c)]
    return f"{hi}{lo}" if r == c else (f"{hi}{lo}s" if c > r else f"{hi}{lo}o")


def model_dist(cnt: dict) -> tuple[float, float, float] | None:
    parsed = cnt["raise"] + cnt["call"] + cnt["check"] + cnt["fold"]
    if parsed == 0:
        return None
    return (cnt["raise"] / parsed,
            (cnt["call"] + cnt["check"]) / parsed,
            cnt["fold"] / parsed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path,
                    default=_ROOT / "logs/eval/range_charts_model/tool_freq_match.png")
    args = ap.parse_args()

    gto = PreflopGto()
    cells_by_spot = json.loads(_MERGED.read_text())["results"]

    nt_match, off_range, tot_w = {}, {}, {}
    all_match_w = all_off_w = all_w = 0.0
    for spot in _SPOTS:
        m_sum = o_sum = w_sum = 0.0
        for r in range(13):
            for c in range(13):
                combos = combos_for_cell(r, c)
                w = len(combos)
                pg = cell_freqs(gto, spot, combos)            # (raise, call, fold)
                pm = model_dist(cells_by_spot[spot][cell_label(r, c)])
                if pm is None:
                    continue
                tvd = 0.5 * sum(abs(a - b) for a, b in zip(pm, pg))
                off = sum(p for p, q in zip(pm, pg) if q < _EPS)  # mass on ~0% actions
                m_sum += (1 - tvd) * w
                o_sum += off * w
                w_sum += w
        nt_match[spot] = 100 * m_sum / w_sum
        off_range[spot] = 100 * o_sum / w_sum
        tot_w[spot] = w_sum
        all_match_w += m_sum; all_off_w += o_sum; all_w += w_sum

    groups = _SPOTS + ["OVERALL"]
    labels = [_SHORT[s] for s in _SPOTS] + ["OVERALL"]
    no_tool = [nt_match[s] for s in _SPOTS] + [100 * all_match_w / all_w]
    off = [off_range[s] for s in _SPOTS] + [100 * all_off_w / all_w]
    with_tool = [100.0] * len(groups)   # tool returns exact GTO frequencies

    print(f"{'group':12s} {'no-tool match':>14s} {'off-range%':>11s} {'with-tool':>10s}")
    for g, nt, o, wt in zip(labels, no_tool, off, with_tool):
        print(f"{g:12s} {nt:>13.1f}% {o:>10.1f}% {wt:>9.1f}%")

    # plot
    x = np.arange(len(groups)); w = 0.38
    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor("#20232a"); ax.set_facecolor("#20232a")
    ax.bar(x - w / 2, no_tool, w, color=_NO_TOOL_C,
           label="No tool — model's own sampled frequencies")
    ax.bar(x + w / 2, with_tool, w, color=_WITH_TOOL_C,
           label="With tool — GTO chart frequencies (= ground truth)")
    for xi, nt, o in zip(x, no_tool, off):
        ax.text(xi - w / 2, nt + 1.3, f"{nt:.0f}", ha="center", color="white",
                fontsize=9, fontweight="bold")
        # off-range mass annotation (the penalised error)
        ax.text(xi - w / 2, nt / 2, f"off-range\n{o:.0f}%", ha="center",
                va="center", color="white", fontsize=8, fontweight="bold")
        ax.annotate(f"+{100-nt:.0f}", xy=(xi, 103), ha="center",
                    color="#ffd166", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_xticks(x); ax.set_xticklabels(labels, color="white", fontsize=11)
    ax.set_ylabel("Frequency match to GTO  (1 − total-variation distance, %)",
                  color="white", fontsize=12)
    ax.tick_params(colors="white")
    for s in ax.spines.values():
        s.set_color("#444")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2,
              fontsize=10, facecolor="#2b2f38", edgecolor="#444", labelcolor="white")
    ax.grid(axis="y", color="#333", linewidth=0.6)
    fig.suptitle("Strict tool-improvement metric: per-hand action-FREQUENCY match to GTO\n"
                 "off-range% = frequency the no-tool model wastes on actions GTO plays <1% "
                 "(e.g. flatting 100%-fold hands)",
                 color="white", fontsize=13, fontweight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.10, left=0.07, right=0.98)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, facecolor="#20232a")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
