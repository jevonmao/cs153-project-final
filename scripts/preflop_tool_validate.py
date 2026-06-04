#!/usr/bin/env python3
"""Validate the preflop GTO range chart against the SFT v4 preflop gold.

No model involved — this checks the *tool* is correct: for every preflop
example in `training_v4/{split}.jsonl`, classify the spot from the prompt
narrative, look up the hand in the range chart, and compare the chart's
recommendation to the gold action GTO Wizard produced.

Two correctness notions (the chart is a mixed strategy, the gold is one
sampled realization, and the two come from *different* solves — GTOW vs the
postflop-solver export — so exact argmax match understates agreement):

  * argmax match  — chart's highest-frequency action == gold action class.
  * in-support     — gold action class has nonzero frequency in the chart
                     (i.e. GTO genuinely plays the gold action sometimes).

Usage:
    python scripts/preflop_tool_validate.py --split test
    python scripts/preflop_tool_validate.py --split test --dump-sizes
    python scripts/preflop_tool_validate.py --split test --show-mismatches 25
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from gto_lookup.preflop import PreflopGto, classify_spot  # noqa: E402

_DATA_DIR = _ROOT / "researcher-api-client" / "src" / "data" / "training_v4"

# action field -> dataset action class
_ACTION_CLASS = {"c": "call", "k": "check", "f": "fold", "b": "raise"}

_FACING_RE = re.compile(r"Before the flop,\s*(.*?)\.\s*(?:\n|$)", re.S)
_AMOUNT_RE = re.compile(r"^b(\d+)")


def extract_facing(human: str) -> str:
    """The 'Before the flop, ...' narrative, or '' for SB's first action."""
    m = _FACING_RE.search(human)
    return m.group(1).strip() if m else ""


def gold_class(action: str) -> str:
    return _ACTION_CLASS.get(action[0], "?") if action else "?"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--data-dir", type=Path, default=_DATA_DIR)
    ap.add_argument("--show-mismatches", type=int, default=0,
                    help="print N argmax-mismatch examples per spot")
    ap.add_argument("--dump-sizes", action="store_true",
                    help="print modal gold raise size per spot and exit")
    args = ap.parse_args()

    gto = PreflopGto()
    path = args.data_dir / f"{args.split}.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    preflop = [r for r in rows if r.get("street") == "preflop"]
    print(f"Loaded {len(rows)} rows, {len(preflop)} preflop, from {path}")
    print(f"Range chart spots covered: {gto.covered_spots()}\n")

    if args.dump_sizes:
        sizes: dict[str, Counter] = defaultdict(Counter)
        for r in preflop:
            if r["action"].startswith("b"):
                human = r["conversations"][1]["value"]
                spot = classify_spot(r["position"], extract_facing(human))
                m = _AMOUNT_RE.match(r["action"])
                if spot and m:
                    sizes[spot][int(m.group(1))] += 1
        for spot in gto.covered_spots():
            modal = sizes[spot].most_common(5)
            print(f"  {spot:18s} modal raise sizes (chips): {modal}")
        return

    # Per-spot tallies.
    spot_total: Counter = Counter()
    spot_argmax_hit: Counter = Counter()
    spot_insupport_hit: Counter = Counter()
    uncovered = 0
    unparsed = 0
    mismatches: dict[str, list] = defaultdict(list)
    # confusion of (gold_class -> chart_action) on covered spots
    confusion: Counter = Counter()

    for r in preflop:
        human = r["conversations"][1]["value"]
        facing = extract_facing(human)
        pos = r["position"]
        spot = classify_spot(pos, facing)
        gcls = gold_class(r["action"])

        if spot is None:
            uncovered += 1
            continue

        res = gto.lookup_spot(r["hole_cards"], spot)
        if res.action is None:
            unparsed += 1
            continue

        # Normalize chart 'check' back to 'call' vs gold: in the limp spot the
        # gold uses 'k' (check); align both onto the same label space.
        chart_action = res.action
        spot_total[spot] += 1
        confusion[(gcls, chart_action)] += 1

        if chart_action == gcls:
            spot_argmax_hit[spot] += 1
        elif len(mismatches[spot]) < args.show_mismatches:
            mismatches[spot].append((r["hole_cards"], gcls, chart_action,
                                     {k: round(v, 3) for k, v in res.frequencies.items()}))

        # in-support: did the chart assign nonzero freq to the gold class?
        gold_freq_key = "call" if gcls == "check" else gcls
        if res.frequencies.get(gold_freq_key, 0.0) > 0.0:
            spot_insupport_hit[spot] += 1

    # -- report -------------------------------------------------------------
    tot = sum(spot_total.values())
    amx = sum(spot_argmax_hit.values())
    sup = sum(spot_insupport_hit.values())
    print("=" * 72)
    print(f"Covered preflop decisions : {tot}")
    print(f"Uncovered (chart n/a)     : {uncovered}  "
          f"({100*uncovered/max(len(preflop),1):.1f}% of preflop)")
    if unparsed:
        print(f"Unparseable hands         : {unparsed}")
    print()
    print(f"ARGMAX match    : {amx}/{tot} = {100*amx/max(tot,1):.1f}%")
    print(f"IN-SUPPORT match: {sup}/{tot} = {100*sup/max(tot,1):.1f}%")
    print()
    print(f"{'spot':18s} {'n':>6s} {'argmax':>8s} {'in-supp':>8s}")
    for spot in gto.covered_spots():
        n = spot_total[spot]
        if not n:
            print(f"{spot:18s} {0:>6d}    (no examples in split)")
            continue
        print(f"{spot:18s} {n:>6d} {100*spot_argmax_hit[spot]/n:>7.1f}% "
              f"{100*spot_insupport_hit[spot]/n:>7.1f}%")

    print("\nConfusion (gold_class -> chart_argmax), covered spots:")
    classes = ["raise", "call", "check", "fold"]
    print(f"  {'gold\\chart':12s}" + "".join(f"{c:>8s}" for c in classes))
    for g in classes:
        row = "".join(f"{confusion.get((g, c), 0):>8d}" for c in classes)
        print(f"  {g:12s}" + row)

    if args.show_mismatches:
        print("\nArgmax mismatches (sample):")
        for spot, items in mismatches.items():
            print(f"  [{spot}]")
            for hole, g, c, fr in items:
                print(f"    {hole}  gold={g:5s} chart={c:5s}  freqs={fr}")


if __name__ == "__main__":
    main()
