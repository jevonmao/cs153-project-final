#!/usr/bin/env python3
"""Safely merge several ``gtow_examples`` collections into one big dataset.

Each input is a corrected, training-ready ``gtow_examples`` JSONL (one GTO
Wizard decision per line; the schema documented in ``src/data/README.md``).
This concatenates them into a single ``gtow_examples_vN.jsonl`` with:

  * **schema validation** — every row must carry the required decision keys;
    malformed / partial rows are dropped and counted.
  * **exact-decision dedup** — two rows describing the *same* GTO decision
    ``(hand_id, street, action_history, gtow_position, gtow_action)`` collapse
    to one. The first occurrence (input-file order) wins.
  * **hand_id collision guard** — GTO Wizard assigns hand_ids from one global
    monotonic counter, so two *separate* collection runs occupy disjoint
    ranges. If a hand_id shows up in more than one input the runs overlap
    (the same hand was collected twice); that's reported, and the duplicate
    decisions are dropped by the dedup above. A *numeric* range overlap
    between inputs is also surfaced as a warning so a genuine id-space
    collision can't slip through silently.
  * **uncorrected-input guard** — refuses ``*_uncorrected.jsonl`` inputs
    unless ``--allow-uncorrected`` is passed, since training on post-action
    state leaks the label (see ``src/data/README.md`` → pre-action correction
    and project memory note ``finetune-post-action-state-leakage``).

The output is written to a **new** versioned file; no input is mutated.

Usage
-----
  cd researcher-api-client
  uv run python scripts/merge_gtow_examples.py \
      --inputs src/data/gtow_examples_v3.jsonl \
               src/data/raw_100k/gtow_examples.jsonl \
      --output src/data/gtow_examples_v4.jsonl

Then build training splits from the merged file:

  uv run python scripts/prepare_training_data.py \
      --input src/data/gtow_examples_v4.jsonl --out-dir src/data/training_v4
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

# The decision keys every valid row must carry (mirrors prepare_training_data's
# _REQUIRED_KEYS, minus common_pot which is unused downstream).
_REQUIRED_KEYS = {
    "hand_id", "street", "board_cards", "total_pot",
    "stacks", "action_history", "gtow_position", "gtow_action",
}
_VALID_STREETS = {"preflop", "flop", "turn", "river"}


def _decision_key(rec: dict) -> tuple:
    """Identity of a single GTO decision — rows sharing this are exact dups."""
    return (
        rec["hand_id"],
        rec["street"],
        tuple(rec["action_history"]),
        rec["gtow_position"],
        rec["gtow_action"],
    )


def _is_valid(rec: dict) -> bool:
    if not _REQUIRED_KEYS.issubset(rec.keys()):
        return False
    if rec["street"] not in _VALID_STREETS:
        return False
    if not isinstance(rec["action_history"], list):
        return False
    if not isinstance(rec["stacks"], dict) or rec["gtow_position"] not in rec["stacks"]:
        return False
    if rec["gtow_action"] in (None, ""):
        return False
    return True


def _load(path: Path) -> tuple[list[dict], int, int]:
    """Return (valid_records, n_malformed, n_invalid)."""
    records: list[dict] = []
    malformed = invalid = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not _is_valid(rec):
                invalid += 1
                continue
            records.append(rec)
    return records, malformed, invalid


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", type=Path, nargs="+", required=True,
                   help="Two or more corrected gtow_examples JSONL files to merge")
    p.add_argument("--output", type=Path, required=True,
                   help="Destination JSONL (must not exist unless --force)")
    p.add_argument("--force", action="store_true",
                   help="Overwrite --output if it already exists")
    p.add_argument("--allow-uncorrected", action="store_true",
                   help="Permit *_uncorrected.jsonl inputs (NOT training-ready; "
                        "post-action state leaks the label)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if len(args.inputs) < 2:
        sys.exit("Need at least two --inputs to merge")
    for inp in args.inputs:
        if not inp.exists():
            sys.exit(f"input not found: {inp}")
        if "_uncorrected" in inp.name and not args.allow_uncorrected:
            sys.exit(f"refusing uncorrected input {inp.name} — train on the "
                     f"corrected gtow_examples_vN.jsonl, or pass --allow-uncorrected")
    if args.output.exists() and not args.force:
        sys.exit(f"output {args.output} exists — pass --force to overwrite")

    seen: set[tuple] = set()
    hand_to_sources: dict[int, set[str]] = defaultdict(set)
    hand_ranges: dict[str, tuple[int, int]] = {}
    merged: list[dict] = []
    per_source: list[tuple[str, int, int, int, int]] = []  # name, kept, dups, malformed, invalid

    for inp in args.inputs:
        records, malformed, invalid = _load(inp)
        kept = dups = 0
        hids = [r["hand_id"] for r in records]
        if hids:
            hand_ranges[inp.name] = (min(hids), max(hids))
        for rec in records:
            key = _decision_key(rec)
            if key in seen:
                dups += 1
                continue
            seen.add(key)
            hand_to_sources[rec["hand_id"]].add(inp.name)
            merged.append(rec)
            kept += 1
        per_source.append((inp.name, kept, dups, malformed, invalid))

    # hand_ids that appeared in more than one input (re-collected overlap).
    cross = {h: s for h, s in hand_to_sources.items() if len(s) > 1}

    # Numeric range-overlap check between every pair of inputs.
    range_overlaps: list[str] = []
    names = list(hand_ranges)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            (alo, ahi), (blo, bhi) = hand_ranges[a], hand_ranges[b]
            if alo <= bhi and blo <= ahi:
                range_overlaps.append(f"{a} [{alo}..{ahi}]  ∩  {b} [{blo}..{bhi}]")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for rec in merged:
            f.write(json.dumps(rec) + "\n")

    total_hands = len({r["hand_id"] for r in merged})

    print("Merge summary")
    print("=" * 60)
    for name, kept, dups, malformed, invalid in per_source:
        lo, hi = hand_ranges.get(name, (0, 0))
        print(f"  {name}")
        print(f"    kept {kept:,} decisions | dropped: {dups:,} dup, "
              f"{malformed:,} malformed, {invalid:,} invalid")
        print(f"    hand_id range: {lo} .. {hi}")
    print("-" * 60)
    print(f"  MERGED: {len(merged):,} decisions across {total_hands:,} hands")
    print(f"  → {args.output}")

    if range_overlaps:
        print("\n[warn] hand_id NUMERIC RANGE overlap between inputs:")
        for line in range_overlaps:
            print(f"    {line}")
        print("    (separate GTOW collection runs should have disjoint ranges; "
              "inspect for an id-space collision)")
    if cross:
        print(f"\n[note] {len(cross):,} hand_id(s) appeared in >1 input "
              f"(re-collected overlap); their duplicate decisions were dropped.")
    if not range_overlaps and not cross:
        print("\n  Clean merge: disjoint hand_id spaces, no cross-source duplicates.")


if __name__ == "__main__":
    main()
