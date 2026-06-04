#!/usr/bin/env python3
"""Merge sampled-range shards and plot the model's implicit preflop ranges
side-by-side with the true GTO ranges.

Input:  logs/eval/range_charts_model/partial_*.json  (from the cluster array,
        scp'd back). Each holds per-cell action counts for a shard's cells.
Output: per-spot model charts, per-spot GTO-vs-model comparisons, and a 5x2
        combined comparison (the headline), plus merged model_ranges.json.

The model emits four action classes; to stay band-comparable with the GTO
charts (raise|call|fold), CHECK is folded into the green/call band (both are
"passive continue"). Raw check and unparse rates are kept in the merged JSON
and printed per spot.

Usage:
    python scripts/plot_model_ranges.py --dir logs/eval/range_charts_model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from gto_lookup.preflop import PreflopGto  # noqa: E402
from scripts.plot_preflop_ranges import (  # noqa: E402
    _RANKS, draw_grid, spot_grid,
)

_SPOTS = ("SB_FIRST_ACTION", "BB_VS_SB_RAISE", "SB_VS_BB_3BET",
          "BB_VS_SB_4BET", "BB_VS_SB_LIMP")

_SHORT = {
    "SB_FIRST_ACTION": "SB first action (open)",
    "BB_VS_SB_RAISE": "BB vs SB open",
    "SB_VS_BB_3BET": "SB vs BB 3-bet",
    "BB_VS_SB_4BET": "BB vs SB 4-bet",
    "BB_VS_SB_LIMP": "BB vs SB limp",
}

# Panel identity colours — make GT vs MODEL unmistakable at a glance.
_GT_ACCENT = "#16a085"      # teal  = GROUND TRUTH
_MODEL_ACCENT = "#e8843a"   # orange = MODEL
# Action band colours (must match between panels so the comparison is valid).
_LEGEND = [
    Patch(facecolor="#e8333a", edgecolor="white", label="raise / 3-bet / 4-bet"),
    Patch(facecolor="#46b34a", edgecolor="white", label="call / check"),
    Patch(facecolor="#3b7dd8", edgecolor="white", label="fold"),
]


def _style(ax, kind: str, spot: str) -> None:
    """Override the title with a coloured ID banner + thick frame so the
    ground-truth and model panels are visually distinct."""
    if kind == "gto":
        accent, head = _GT_ACCENT, "GROUND TRUTH · GTO solver"
    else:
        accent, head = _MODEL_ACCENT, "MODEL · v4-postflop (no tool)"
    ax.set_title(f"{head}\n{_SHORT.get(spot, spot)}", fontsize=12,
                 fontweight="bold", color="white",
                 bbox=dict(facecolor=accent, edgecolor="none",
                           boxstyle="round,pad=0.45"))
    ax.add_patch(Rectangle((0, 0), 13, 13, fill=False, edgecolor=accent,
                           linewidth=6, zorder=20))


def _legend(fig) -> None:
    fig.legend(handles=_LEGEND, loc="lower center", ncol=3, fontsize=12,
               frameon=False, labelcolor="white")


def label_to_rc(label: str) -> tuple[int, int]:
    hi, lo = label[0], label[1]
    i, j = _RANKS.index(hi), _RANKS.index(lo)
    if label.endswith("o"):      # offsuit -> lower-left (row>col)
        return j, i
    return i, j                  # pair (i==j) or suited (col>row)


def merge_partials(dir_: Path) -> dict:
    merged: dict[str, dict[str, dict]] = {s: {} for s in _SPOTS}
    meta = {}
    files = sorted(dir_.glob("partial_*.json"))
    if not files:
        raise SystemExit(f"no partial_*.json under {dir_}")
    for fp in files:
        d = json.loads(fp.read_text())
        meta = {k: d[k] for k in ("model", "samples", "temperature") if k in d}
        for spot, cells in d["results"].items():
            merged[spot].update(cells)
    print(f"merged {len(files)} shards; meta={meta}")
    return {"meta": meta, "results": merged}


def model_grid(cells: dict[str, dict]) -> list[list[tuple[float, float, float]]]:
    """13x13 (raise, call+check, fold) frequencies, normalized over parsed."""
    grid = [[(0.0, 0.0, 0.0) for _ in range(13)] for _ in range(13)]
    for label, cnt in cells.items():
        parsed = cnt["raise"] + cnt["call"] + cnt["check"] + cnt["fold"]
        if parsed == 0:
            continue
        fr = cnt["raise"] / parsed
        fc = (cnt["call"] + cnt["check"]) / parsed   # passive continue
        ff = cnt["fold"] / parsed
        r, c = label_to_rc(label)
        grid[r][c] = (fr, fc, ff)
    return grid


def spot_rates(cells: dict[str, dict]) -> tuple[float, float]:
    """(mean check-share, mean unparse-share) across cells for reporting."""
    chk = unp = tot = 0
    for cnt in cells.values():
        chk += cnt["check"]
        unp += cnt["unparsed"]
        tot += cnt["n"]
    if tot == 0:
        return 0.0, 0.0
    return chk / tot, unp / tot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=_ROOT / "logs/eval/range_charts_model")
    args = ap.parse_args()

    merged = merge_partials(args.dir)
    (args.dir / "model_ranges.json").write_text(json.dumps(merged, indent=0))

    gto = PreflopGto()
    spots = [s for s in _SPOTS if s in gto.ranges]

    m_grids, g_grids = {}, {}
    print(f"\n{'spot':18s} {'cells':>6s} {'check%':>7s} {'unparse%':>9s}")
    for spot in spots:
        cells = merged["results"][spot]
        m_grids[spot] = model_grid(cells)
        g_grids[spot] = spot_grid(gto, spot)
        chk, unp = spot_rates(cells)
        print(f"{spot:18s} {len(cells):>6d} {100*chk:>6.1f}% {100*unp:>8.1f}%")

    # per-spot model chart + per-spot GROUND-TRUTH-vs-MODEL comparison
    for spot in spots:
        fig, ax = plt.subplots(figsize=(7.2, 8.2))
        draw_grid(ax, m_grids[spot], "")
        _style(ax, "model", spot)
        _legend(fig)
        fig.subplots_adjust(top=0.84, bottom=0.10, left=0.03, right=0.97)
        fig.savefig(args.dir / f"range_{spot}.png", dpi=130, facecolor="#20232a")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(15.5, 9.0))
        draw_grid(axes[0], g_grids[spot], "")
        _style(axes[0], "gto", spot)
        draw_grid(axes[1], m_grids[spot], "")
        _style(axes[1], "model", spot)
        _legend(fig)
        fig.subplots_adjust(top=0.85, bottom=0.09, left=0.02, right=0.98, wspace=0.06)
        fig.savefig(args.dir / f"compare_{spot}.png", dpi=120, facecolor="#20232a")
        plt.close(fig)
        print(f"wrote compare_{spot}.png")

    # headline 5x2 combined comparison (left column = GROUND TRUTH, right = MODEL)
    fig, axes = plt.subplots(len(spots), 2, figsize=(15.5, 8.0 * len(spots)))
    for i, spot in enumerate(spots):
        draw_grid(axes[i][0], g_grids[spot], "")
        _style(axes[i][0], "gto", spot)
        draw_grid(axes[i][1], m_grids[spot], "")
        _style(axes[i][1], "model", spot)
    fig.suptitle("Preflop ranges — GROUND TRUTH (teal, left) vs MODEL "
                 "v4-postflop sampled no-tool (orange, right)", fontsize=16,
                 color="white", fontweight="bold")
    _legend(fig)
    fig.subplots_adjust(top=0.95, bottom=0.03, left=0.02, right=0.98,
                        hspace=0.30, wspace=0.06)
    fig.savefig(args.dir / "compare_ALL.png", dpi=100, facecolor="#20232a")
    plt.close(fig)
    print(f"wrote {args.dir / 'compare_ALL.png'}")


if __name__ == "__main__":
    main()
