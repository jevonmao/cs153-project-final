#!/usr/bin/env python3
"""Why is the preflop tool's end-to-end action match only ~70%?

The tool-call experiment showed the model emits ~100% correct tool calls, yet
end-to-end action match vs GTOW gold is 69.9% — exactly the oracle ceiling
(chart on TRUE args). So the deviation is entirely chart-vs-gold, not model
error. This script decomposes that gap.

For every preflop test example, classify the spot, look up the chart strategy,
and bucket the outcome:

  HIT            chart argmax == gold action class
  MISS_MIXED     gold != argmax but chart plays gold with freq >= 0.15
                 (both are real GTO lines; argmax-vs-sampled is the only diff)
  MISS_MARGINAL  chart plays gold with freq in (0, 0.15] (low-freq line)
  MISS_HARD      chart plays gold with freq == 0 (genuine solve disagreement)
  UNCOVERED      node not in the chart (auto-miss in the experiment)

Key control: GTOW gold is ONE sampled action from a mixed strategy. Even a
chart identical to GTOW can only argmax-match a sampled gold at ~the mean
max-frequency rate. We print that ceiling so "deviation" can be read as
"mixing artifact" vs "real disagreement".

Also tests the bet-size hypothesis for 3bet/4bet spots: the chart is a single
solve at one raise size, but GTOW uses many; match rate should fall as the
gold facing size departs from the chart's.

Usage:
    python scripts/preflop_deviation_analysis.py --split test
    python scripts/preflop_deviation_analysis.py --split test --examples 8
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
_ACTION_CLASS = {"c": "call", "k": "check", "f": "fold", "b": "raise"}
_FACING_RE = re.compile(r"Before the flop,\s*(.*?)\.\s*(?:\n|$)", re.S)
_MIXED_THRESH = 0.15


def extract_facing(human: str) -> str:
    m = _FACING_RE.search(human)
    return m.group(1).strip() if m else ""


def last_raise_size(facing: str) -> int | None:
    """The chip size of the most recent raise in the facing string — i.e. the
    bet the hero is responding to."""
    sizes = [int(x) for x in re.findall(r"raise (\d+) chips", facing)]
    return sizes[-1] if sizes else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--examples", type=int, default=6,
                    help="spot-check examples to print per (spot, bucket)")
    args = ap.parse_args()

    gto = PreflopGto()
    rows = [json.loads(l) for l in (_DATA_DIR / f"{args.split}.jsonl")
            .read_text().splitlines()]
    preflop = [r for r in rows if r.get("street") == "preflop"]

    buckets: Counter = Counter()
    by_spot_bucket: dict[str, Counter] = defaultdict(Counter)
    maxfreq_sum = 0.0
    maxfreq_n = 0
    samples: dict[tuple, list] = defaultdict(list)
    # 3bet/4bet size sensitivity: spot -> size -> [hit, total]
    size_hit: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    gold_class_total: Counter = Counter()

    for r in preflop:
        human = r["conversations"][1]["value"]
        facing = extract_facing(human)
        pos = r["position"]
        spot = classify_spot(pos, facing)
        gold = _ACTION_CLASS.get(r["action"][0], "?")
        gold_class_total[gold] += 1

        if spot is None:
            buckets["UNCOVERED"] += 1
            if len(samples[("UNCOVERED", "")]) < args.examples:
                samples[("UNCOVERED", "")].append((r["hole_cards"], pos, facing, gold))
            continue

        res = gto.lookup_spot(r["hole_cards"], spot)
        fr = res.frequencies
        chart_action = res.action
        # align gold 'check' onto the chart's 'call' frequency key
        gold_freq_key = "call" if gold == "check" else gold
        gold_fr = fr.get(gold_freq_key, 0.0)
        if fr:
            maxfreq_sum += max(fr.values())
            maxfreq_n += 1

        hit = (chart_action == gold) or (chart_action == "check" and gold == "check")
        if hit:
            bucket = "HIT"
        elif gold_fr >= _MIXED_THRESH:
            bucket = "MISS_MIXED"
        elif gold_fr > 0.0:
            bucket = "MISS_MARGINAL"
        else:
            bucket = "MISS_HARD"
        buckets[bucket] += 1
        by_spot_bucket[spot][bucket] += 1

        if bucket != "HIT" and len(samples[(spot, bucket)]) < args.examples:
            samples[(spot, bucket)].append(
                (r["hole_cards"], r["action"], gold, chart_action,
                 {k: round(v, 3) for k, v in fr.items()}, facing))

        # size sensitivity for the contested raise spots
        if spot in ("SB_VS_BB_3BET", "BB_VS_SB_RAISE", "BB_VS_SB_4BET"):
            sz = last_raise_size(facing)
            if sz is not None:
                size_hit[spot][sz][1] += 1
                size_hit[spot][sz][0] += int(hit)

    n = len(preflop)
    covered = n - buckets["UNCOVERED"]
    hits = buckets["HIT"]
    print(f"Preflop test examples: {n}  (covered {covered}, uncovered "
          f"{buckets['UNCOVERED']})")
    print(f"Gold class distribution: {dict(gold_class_total)}\n")

    print("=== Deviation decomposition (over all preflop) ===")
    order = ["HIT", "MISS_MIXED", "MISS_MARGINAL", "MISS_HARD", "UNCOVERED"]
    for b in order:
        c = buckets[b]
        print(f"  {b:14s} {c:5d}  {100*c/n:5.1f}%")
    print(f"\n  end-to-end action match (HIT/all)         = {100*hits/n:.1f}%")
    print(f"  argmax match among COVERED (HIT/covered)  = {100*hits/covered:.1f}%")
    if maxfreq_n:
        ceil = maxfreq_sum / maxfreq_n
        print(f"\n  mean chart max-frequency (covered)        = {ceil:.3f}")
        print(f"    => if gold is SAMPLED from a chart-identical strategy,")
        print(f"       expected argmax match ceiling ~ {100*ceil:.1f}%.")
        print(f"    Actual covered argmax match {100*hits/covered:.1f}% vs ceiling "
              f"{100*ceil:.1f}% — the gap to 100% is mostly mixing, not error.")

    print("\n=== Per-spot buckets ===")
    print(f"  {'spot':18s} {'n':>5s} {'HIT%':>6s} {'MIX%':>6s} {'MARG%':>6s} {'HARD%':>6s}")
    for spot in gto.covered_spots():
        cc = by_spot_bucket[spot]
        t = sum(cc.values())
        if not t:
            continue
        print(f"  {spot:18s} {t:>5d} {100*cc['HIT']/t:>5.1f} "
              f"{100*cc['MISS_MIXED']/t:>5.1f} {100*cc['MISS_MARGINAL']/t:>5.1f} "
              f"{100*cc['MISS_HARD']/t:>5.1f}")

    print("\n=== Bet-size sensitivity (contested raise spots) ===")
    print("  hit rate by the raise size the hero is facing "
          "(chart is a single-size solve):")
    for spot in ("BB_VS_SB_RAISE", "SB_VS_BB_3BET", "BB_VS_SB_4BET"):
        if spot not in size_hit:
            continue
        print(f"  [{spot}]  chart raise size assumption: see _RAISE_SIZE_CHIPS")
        for sz in sorted(size_hit[spot]):
            hh, tt = size_hit[spot][sz]
            if tt >= 10:
                print(f"     facing {sz:>6d} chips:  {hh:>4d}/{tt:<4d} = {100*hh/tt:5.1f}%")

    print("\n=== Spot-check examples (misses) ===")
    for (spot, bucket), items in sorted(samples.items()):
        if bucket == "" or not items:
            continue
        print(f"\n  [{spot} / {bucket}]")
        for it in items:
            if spot == "UNCOVERED":
                continue
            hole, raw_act, gold, chart, fr, facing = it
            print(f"    {hole}  gold={gold:5s}(tok {raw_act:<6s}) chart={chart:5s}  "
                  f"freqs={fr}")
            print(f"        facing: {facing or '(SB first)'}")

    if samples[("UNCOVERED", "")]:
        print("\n  [UNCOVERED] (chart has no range for these nodes)")
        for hole, pos, facing, gold in samples[("UNCOVERED", "")]:
            print(f"    {hole}  pos={pos} gold={gold}  facing: {facing}")


if __name__ == "__main__":
    main()
