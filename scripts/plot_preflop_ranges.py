#!/usr/bin/env python3
"""Render the HU 200BB preflop ranges as standard 13x13 hand-grid charts.

For each covered spot, aggregate the per-combo solver frequencies up to the
169 hand classes (pairs on the diagonal, suited upper-right, offsuit
lower-left) and draw each cell as horizontal action bands:

    red   = RAISE   (open / 3bet / 4bet / 5bet depending on spot)
    green = CALL     (in the limp spot CALL = check)
    blue  = FOLD

One PNG per spot plus a combined figure, written to --out-dir.

Usage:
    python scripts/plot_preflop_ranges.py --out-dir logs/eval/range_charts
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from gto_lookup.preflop import PreflopGto, _CALL_IS_CHECK  # noqa: E402

_RANKS = "AKQJT98765432"
_SUITS = "cdhs"

# colours tuned to the reference chart
_C_RAISE = "#e8333a"
_C_CALL = "#46b34a"
_C_FOLD = "#3b7dd8"

_SPOT_TITLE = {
    "SB_FIRST_ACTION": "SB first action  (red=open  green=limp  blue=fold)",
    "BB_VS_SB_RAISE": "BB vs SB open  (red=3bet  green=call  blue=fold)",
    "SB_VS_BB_3BET": "SB vs BB 3bet  (red=4bet  green=call  blue=fold)",
    "BB_VS_SB_4BET": "BB vs SB 4bet  (red=5bet  green=call  blue=fold)",
    "BB_VS_SB_LIMP": "BB vs SB limp  (red=raise  green=check)",
}


def combos_for_cell(r: int, c: int) -> list[str]:
    """Canonical combo keys (higher card first) for the hand class at grid
    cell (row r, col c) with ranks ordered A..2."""
    hi_rank, lo_rank = _RANKS[min(r, c)], _RANKS[max(r, c)]
    out = []
    if r == c:  # pair
        for i in range(len(_SUITS)):
            for j in range(i + 1, len(_SUITS)):
                # higher suit first (s>h>d>c): _SUITS[j] is higher
                out.append(f"{hi_rank}{_SUITS[j]}{hi_rank}{_SUITS[i]}")
    elif c > r:  # suited (upper-right): same suit
        for s in _SUITS:
            out.append(f"{hi_rank}{s}{lo_rank}{s}")
    else:  # offsuit (lower-left): different suits
        for s1 in _SUITS:
            for s2 in _SUITS:
                if s1 != s2:
                    out.append(f"{hi_rank}{s1}{lo_rank}{s2}")
    return out


def cell_freqs(gto: PreflopGto, spot: str, combos: list[str]) -> tuple[float, float, float]:
    """Mean (raise, call, fold) frequency over the cell's combos."""
    tbl = gto.ranges[spot]
    raise_t, call_t, fold_t = tbl.get("RAISE", {}), tbl.get("CALL", {}), tbl.get("FOLD", {})
    sr = sc = sf = 0.0
    for combo in combos:
        r = raise_t.get(combo, 0.0)
        c = call_t.get(combo, 0.0)
        f = fold_t.get(combo, 0.0)
        tot = r + c + f
        if tot == 0:
            f = 1.0  # combo never listed => pure fold
            tot = 1.0
        sr += r / tot
        sc += c / tot
        sf += f / tot
    n = len(combos)
    return sr / n, sc / n, sf / n


def spot_grid(gto: PreflopGto, spot: str) -> list[list[tuple[float, float, float]]]:
    """13x13 grid of (raise, call, fold) frequencies for a GTO spot."""
    return [[cell_freqs(gto, spot, combos_for_cell(r, c)) for c in range(13)]
            for r in range(13)]


def draw_grid(ax, grid: list[list[tuple[float, float, float]]], title: str) -> None:
    """Render a 13x13 grid of (raise, call, fold) freqs as the standard hand
    matrix: pairs on the diagonal, suited upper-right, offsuit lower-left,
    each cell a left->right raise|call|fold band."""
    for r in range(13):
        for c in range(13):
            fr, fc, ff = grid[r][c]
            x0, y0 = c, 12 - r  # row 0 at top
            x = x0
            for w, col in ((fr, _C_RAISE), (fc, _C_CALL), (ff, _C_FOLD)):
                if w > 0:
                    ax.add_patch(Rectangle((x, y0), w, 1, facecolor=col,
                                           edgecolor="none"))
                    x += w
            ax.add_patch(Rectangle((x0, y0), 1, 1, fill=False,
                                   edgecolor="#1b1b1b", linewidth=0.8))
            hi, lo = _RANKS[min(r, c)], _RANKS[max(r, c)]
            label = (f"{hi}{lo}" if r == c
                     else f"{hi}{lo}s" if c > r else f"{hi}{lo}o")
            ax.text(x0 + 0.06, y0 + 0.82, label, fontsize=6.5,
                    color="white", weight="bold", va="top")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 13)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def draw_spot(ax, gto: PreflopGto, spot: str) -> None:
    draw_grid(ax, spot_grid(gto, spot), _SPOT_TITLE.get(spot, spot))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=_ROOT / "logs/eval/range_charts")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gto = PreflopGto()
    spots = gto.covered_spots()

    # individual PNGs
    for spot in spots:
        fig, ax = plt.subplots(figsize=(7, 7))
        draw_spot(ax, gto, spot)
        fig.tight_layout()
        out = args.out_dir / f"range_{spot}.png"
        fig.savefig(out, dpi=130, facecolor="#20232a")
        plt.close(fig)
        print(f"wrote {out}")

    # combined figure (2x3 grid)
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    for ax, spot in zip(axes.flat, spots):
        draw_spot(ax, gto, spot)
    for ax in axes.flat[len(spots):]:
        ax.axis("off")
    fig.suptitle("HU 200BB preflop GTO ranges  (red=raise/aggro  green=call/check  blue=fold)",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = args.out_dir / "range_ALL.png"
    fig.savefig(out, dpi=110, facecolor="#20232a")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
