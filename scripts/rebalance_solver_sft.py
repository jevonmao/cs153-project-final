#!/usr/bin/env python3
"""Post-hoc action balancing for solver SFT datasets.

Reads a generated action_sft.jsonl and produces a balanced version where
call / fold / check / bet counts are equal (capped to the minimum of the
four). Raise and all-in rows are kept as-is (they will be somewhat less
frequent than the four main classes, which is intentional).

Usage:
    python rebalance_solver_sft.py \\
        --input  /path/to/action_sft.jsonl \\
        --output /path/to/action_sft_balanced.jsonl \\
        --seed   42

The output is randomly shuffled so the action classes are interleaved.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def _action_type(response: str) -> str:
    text = response.split("<action>")[1].split("</action>")[0].strip()
    first = text.split()[0]
    if first == "all-in":
        return "allin"
    return first  # check / call / fold / bet / raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input",  type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed",   type=int, default=42)
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"reading {args.input} ...", flush=True)
    buckets: dict[str, list[str]] = defaultdict(list)
    with open(args.input) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            d = json.loads(line)
            buckets[_action_type(d["response"])].append(line)

    print("raw counts:")
    for k, v in sorted(buckets.items(), key=lambda x: -len(x[1])):
        print(f"  {k:8s}: {len(v):,}")

    # Even-out call / fold / check / bet; keep raise and allin whole.
    balance_keys = {"call", "fold", "check", "bet"}
    present = {k for k in balance_keys if k in buckets}
    if len(present) < len(balance_keys):
        missing = balance_keys - present
        print(f"[warn] missing action types in dataset: {missing}; "
              f"balancing over present types only")

    target = min(len(buckets[k]) for k in present)
    print(f"\ntarget per balanced class: {target:,}")

    rng = random.Random(args.seed)
    rows: list[str] = []
    for k, lines in sorted(buckets.items()):
        if k in balance_keys:
            chosen = rng.sample(lines, target)
        else:
            chosen = lines  # raise / allin kept whole
        rows.extend(chosen)
        kept = len(chosen)
        print(f"  {k:8s}: {len(lines):,} → {kept:,}")

    rng.shuffle(rows)

    print(f"\nwriting {len(rows):,} rows to {args.output} ...", flush=True)
    with open(args.output, "w") as f:
        for line in rows:
            f.write(line + "\n")

    print("done.")


if __name__ == "__main__":
    main()
