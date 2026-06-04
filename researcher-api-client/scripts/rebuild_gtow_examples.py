#!/usr/bin/env python3
"""Rebuild ``gtow_examples_vN.jsonl`` from scratch using only ``action_history``
as ground truth, fixing the post-action street-drift bug in
``collect_data.py:extract_gtow_examples``.

The collector recorded ``street`` and ``board_cards`` from the GameState we
received *after* GTOW's action — by which point the engine had often already
advanced to the next street and dealt new cards. ~37% of postflop records
in v3 were mis-labeled this way (e.g. a GTOW preflop call stamped with
``street='flop'`` and the flop cards). The legacy ``fix_post_action_drift.py``
trusts ``street`` and so silently no-ops on these rows.

This script reconstructs every derivable field from ``action_history`` alone:

    street     = ['preflop','flop','turn','river'][min(n_underscores, 3)]
    board      = first {0,3,4,5} cards of the over-long stored board
    total_pot  = blinds + per-street commits accumulated by re-simulating
    stacks     = 20_000 - total_committed per player

``hand_id``, ``gtow_position``, ``gtow_action``, ``gtow_hole_cards``,
``common_pot`` are kept unchanged (the first four are already correct;
``common_pot`` is unused downstream).

Idempotent: re-running on an already-clean file leaves the records bit-
identical.

USAGE
-----
    cd researcher-api-client
    python scripts/rebuild_gtow_examples.py \\
        --input src/data/gtow_examples_v3.jsonl \\
        --output src/data/gtow_examples_v3.jsonl    # in-place
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SB = 50.0
_BB = 100.0
_START = 20000.0

_STREETS = ("preflop", "flop", "turn", "river")
_CARDS_PER_STREET = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}


def _split_streets(history: list[str]) -> list[list[str]]:
    streets: list[list[str]] = []
    current: list[str] = []
    for tok in history:
        if tok == "_":
            streets.append(current)
            current = []
        else:
            current.append(tok)
    streets.append(current)
    return streets


def rebuild(rec: dict) -> dict:
    """Return a copy of ``rec`` with street / board_cards / total_pot /
    stacks re-derived from action_history."""
    history = list(rec.get("action_history") or [])
    n_underscores = sum(1 for t in history if t == "_")
    street = _STREETS[min(n_underscores, 3)]

    n_cards = _CARDS_PER_STREET[street]
    board_full = rec.get("board_cards") or ""
    board_visible = board_full[: n_cards * 2]

    total = {"SB": 0.0, "BB": 0.0}
    active: set[str] = {"SB", "BB"}
    for i, street_actions in enumerate(_split_streets(history)):
        is_preflop = i == 0
        order = ["SB", "BB"] if is_preflop else ["BB", "SB"]
        street_committed = {
            "SB": _SB if is_preflop else 0.0,
            "BB": _BB if is_preflop else 0.0,
        }
        cur_bet = _BB if is_preflop else 0.0
        pos_idx = 0
        for tok in street_actions:
            if not active:
                break
            actor = order[pos_idx % 2]
            while actor not in active:
                pos_idx += 1
                actor = order[pos_idx % 2]
            if tok == "f":
                active.discard(actor)
                pos_idx += 1
            elif tok == "k":
                pos_idx += 1
            elif tok == "c":
                street_committed[actor] = cur_bet
                pos_idx += 1
            elif tok.startswith("b"):
                try:
                    amt = float(tok[1:])
                except ValueError as exc:
                    raise ValueError(f"bad bet token {tok!r}") from exc
                street_committed[actor] = amt
                cur_bet = max(cur_bet, amt)
                pos_idx += 1
            else:
                raise ValueError(f"unknown action token {tok!r}")
        for p in ("SB", "BB"):
            total[p] += street_committed[p]

    fixed = dict(rec)
    fixed["street"] = street
    fixed["board_cards"] = board_visible
    fixed["total_pot"] = total["SB"] + total["BB"]
    fixed["stacks"] = {
        "SB": _START - total["SB"],
        "BB": _START - total["BB"],
    }
    return fixed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"missing input: {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Read all input first so --input and --output can be the same path.
    with open(args.input) as f:
        raw = [json.loads(l) for l in f if l.strip()]

    n_in = len(raw)
    n_street_changed = 0
    n_pot_changed = 0
    n_errors = 0
    out_rows: list[dict] = []

    for r in raw:
        try:
            f = rebuild(r)
        except (ValueError, KeyError, TypeError) as exc:
            n_errors += 1
            if n_errors <= 5:
                print(f"[warn] hand={r.get('hand_id')}: {exc}", file=sys.stderr)
            continue
        if f["street"] != r.get("street"):
            n_street_changed += 1
        if abs(float(r.get("total_pot", 0.0)) - f["total_pot"]) > 0.5:
            n_pot_changed += 1
        out_rows.append(f)

    with open(args.output, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")

    print(f"in={n_in:,}  out={len(out_rows):,}  errors={n_errors:,}")
    print(f"street relabeled: {n_street_changed:,}  pot corrected: {n_pot_changed:,}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
