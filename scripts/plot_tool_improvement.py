#!/usr/bin/env python3
"""Quantify and plot the preflop accuracy lift from tool calling.

Two policies, both scored on the same v4 preflop test set vs GTOW gold:

  * NO TOOL    — the postflop-only model's own native <action> (greedy).
                 Data: logs/eval/preflop_baseline_full.jsonl
                 (scripts/preflop_tool_experiment.py --baseline).
  * WITH TOOL  — the model emits a preflop_gto tool call (100% emission,
                 99.9% correct args) and plays the chart's recommended action.
                 Since args are ~100% correct, this equals the chart's action
                 on the true spot, computed here directly from PreflopGto.

Metrics (action class = raise/call/check/fold vs GTOW gold):
  * accuracy      — recommended action == gold (exact).
  * GTO-consistent — gold is in the chart's nonzero-frequency support
                     (the fair ceiling, since the solver chart and GTOW are
                     different solves — see deviation analysis).

Output: grouped bar chart per spot + overall → tool_improvement.png.

Usage:
    python scripts/plot_tool_improvement.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from gto_lookup.preflop import PreflopGto, classify_spot  # noqa: E402

_DATA = _ROOT / "researcher-api-client" / "src" / "data" / "training_v4" / "test.jsonl"
_BASELINE = _ROOT / "logs" / "eval" / "preflop_baseline_full.jsonl"
_ACTION_CLASS = {"c": "call", "k": "check", "f": "fold", "b": "raise"}
_FACING_RE = re.compile(r"Before the flop,\s*(.*?)\.\s*(?:\n|$)", re.S)

_SPOTS = ["SB_FIRST_ACTION", "BB_VS_SB_RAISE", "SB_VS_BB_3BET",
          "BB_VS_SB_4BET", "BB_VS_SB_LIMP"]
_SHORT = {"SB_FIRST_ACTION": "SB open", "BB_VS_SB_RAISE": "BB vs open",
          "SB_VS_BB_3BET": "SB vs 3bet", "BB_VS_SB_4BET": "BB vs 4bet",
          "BB_VS_SB_LIMP": "BB vs limp"}

_NO_TOOL_C = "#e8843a"     # orange
_WITH_TOOL_C = "#16a085"   # teal
_CONSISTENT_C = "#7fd3c4"  # light teal (in-support ceiling)


def extract_facing(human: str) -> str:
    m = _FACING_RE.search(human)
    return m.group(1).strip() if m else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path,
                    default=_ROOT / "logs/eval/range_charts_model/tool_improvement.png")
    args = ap.parse_args()

    gto = PreflopGto()
    rows = [json.loads(l) for l in _DATA.read_text().splitlines()]
    preflop = [r for r in rows if r.get("street") == "preflop"]

    # --- WITH TOOL (chart on true spot) + GTO-consistent, per spot ---
    wt_hit = Counter(); wt_sup = Counter(); spot_tot = Counter()
    n_all = 0; wt_hit_all = 0; wt_sup_all = 0
    gold_by_spot: dict = defaultdict(Counter)
    for r in preflop:
        n_all += 1
        human = r["conversations"][1]["value"]
        spot = classify_spot(r["position"], extract_facing(human))
        gold = _ACTION_CLASS.get(r["action"][0], "?")
        if spot is None:
            continue  # uncovered: counts against the overall denominator only
        spot_tot[spot] += 1
        res = gto.lookup_spot(r["hole_cards"], spot)
        if res.action == gold:
            wt_hit[spot] += 1; wt_hit_all += 1
        gkey = "call" if gold == "check" else gold
        if res.frequencies.get(gkey, 0.0) > 0.0:
            wt_sup[spot] += 1; wt_sup_all += 1

    # --- NO TOOL (native action) per spot, from baseline jsonl ---
    nt_hit = Counter(); nt_tot = Counter(); nt_hit_all = 0; nt_all = 0
    for l in _BASELINE.read_text().splitlines():
        d = json.loads(l)
        nt_all += 1
        ok = d.get("pred") == d.get("gold")
        nt_hit_all += int(ok)
        s = d.get("spot")
        if s:
            nt_tot[s] += 1; nt_hit[s] += int(ok)

    # --- assemble per-group numbers ---
    groups = _SPOTS + ["OVERALL"]
    labels = [_SHORT[s] for s in _SPOTS] + ["OVERALL"]
    no_tool = [100 * nt_hit[s] / nt_tot[s] if nt_tot[s] else 0 for s in _SPOTS]
    with_tool = [100 * wt_hit[s] / spot_tot[s] if spot_tot[s] else 0 for s in _SPOTS]
    consistent = [100 * wt_sup[s] / spot_tot[s] if spot_tot[s] else 0 for s in _SPOTS]
    no_tool.append(100 * nt_hit_all / max(nt_all, 1))
    with_tool.append(100 * wt_hit_all / max(n_all, 1))
    consistent.append(100 * wt_sup_all / max(n_all, 1))

    print(f"{'group':12s} {'no-tool':>8s} {'with-tool':>10s} {'GTO-consistent':>15s}")
    for g, nt, wt, cs in zip(labels, no_tool, with_tool, consistent):
        print(f"{g:12s} {nt:>7.1f}% {wt:>9.1f}% {cs:>14.1f}%")

    # --- plot ---
    import numpy as np
    x = np.arange(len(groups))
    w = 0.38
    fig, ax = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor("#20232a")
    ax.set_facecolor("#20232a")

    b1 = ax.bar(x - w / 2, no_tool, w, label="No tool (model's own preflop)",
                color=_NO_TOOL_C)
    # with-tool bar, with the GTO-consistent ceiling as a lighter cap
    b2 = ax.bar(x + w / 2, with_tool, w, label="With tool (GTO chart action)",
                color=_WITH_TOOL_C)
    cap = [c - t for c, t in zip(consistent, with_tool)]
    ax.bar(x + w / 2, cap, w, bottom=with_tool, color=_CONSISTENT_C, alpha=0.55,
           label="With tool — GTO-consistent (in-support) ceiling")

    for xi, nt, wt in zip(x, no_tool, with_tool):
        ax.text(xi - w / 2, nt + 1.2, f"{nt:.0f}", ha="center", color="white",
                fontsize=9, fontweight="bold")
        ax.text(xi + w / 2, wt + 1.2, f"{wt:.0f}", ha="center", color="white",
                fontsize=9, fontweight="bold")
        ax.annotate(f"+{wt-nt:.0f}", xy=(xi, max(nt, wt) + 6), ha="center",
                    color="#ffd166", fontsize=10, fontweight="bold")

    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="white", fontsize=11)
    ax.set_ylabel("Preflop action accuracy vs GTOW gold (%)", color="white", fontsize=12)
    ax.tick_params(colors="white")
    for s in ax.spines.values():
        s.set_color("#444")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3,
              fontsize=9.5, facecolor="#2b2f38", edgecolor="#444",
              labelcolor="white")
    ax.grid(axis="y", color="#333", linewidth=0.6)
    fig.suptitle("Preflop tool calling lifts the postflop-only v4 model's accuracy\n"
                 "(no tool = its own action;  with tool = delegate to GTO range chart)",
                 color="white", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.015,
             "Tool-call reliability: 100% well-formed emission · 99.9% correct args "
             "(hand+spot) · 0 retraining",
             ha="center", color="#9aa", fontsize=9)

    fig.subplots_adjust(top=0.83, bottom=0.13, left=0.07, right=0.98)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, facecolor="#20232a")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
