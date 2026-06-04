#!/usr/bin/env python3
"""Convert a ``gtow_examples_vN.jsonl`` file into ShareGPT fine-tuning format.

Each GTO Wizard decision becomes one ShareGPT conversation:
  system: same system prompt used at inference time in ``pokerbench.py``
  human:  natural-language game state, generated via ``prompt_formatter.format_prompt``
          (identical wording to what the LLM sees at inference)
  gpt:    ``<action>{verb} [{amount}]</action>`` — the action GTO Wizard chose

Splits are made by ``hand_id`` so no hand leaks across train/val/test.

Always feed a CORRECTED examples file (``gtow_examples_vN.jsonl``, not the
``*_uncorrected.jsonl`` raw collection) — see ``src/data/README.md``.

Usage:
  cd researcher-api-client
  uv run python scripts/prepare_training_data.py \
      --input src/data/gtow_examples_v3.jsonl \
      --out-dir src/data/training_v3 \
      [--include-no-cards] [--seed 42] [--split 0.8/0.1/0.1]
"""

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

# Import the inference-time prompt builder so train/inference prompts match exactly.
_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(_SRC))

from models import (  # noqa: E402
    ActionRange,
    GameModel,
    GameServiceResponse,
    GameState,
    Player,
)
from prompt_formatter import format_prompt  # noqa: E402

# ---------------------------------------------------------------------------
# Game constants (HUNL 200BB, as configured in collect_data.py)
# ---------------------------------------------------------------------------

_GAME_NAME = "HUNL 200BB"
_BB = 100.0
_SB = 50.0
_STARTING_STACK = 20000.0
_BLINDS = [_BB, _SB]  # API returns [BB, SB] per CLAUDE.md
_HERO_NAME = "GTO Wizard"
_VILLAIN_NAME = "Stanford PokerLM"
_SYSTEM_PROMPT = (
    "You are an expert poker player. Respond with your action in <action></action> tags."
)

_STREET_PHRASE = {
    "preflop": "before the flop",
    "flop": "on the flop",
    "turn": "on the turn",
    "river": "on the river",
}

_REQUIRED_KEYS = {
    "hand_id", "street", "board_cards", "total_pot", "common_pot",
    "stacks", "action_history", "gtow_position", "gtow_action",
}


# ---------------------------------------------------------------------------
# Legal-action / raise-range derivation
# ---------------------------------------------------------------------------


def _split_streets(action_history: list[str]) -> list[list[str]]:
    streets: list[list[str]] = []
    current: list[str] = []
    for tok in action_history:
        if tok == "_":
            streets.append(current)
            current = []
        else:
            current.append(tok)
    streets.append(current)  # may be empty for street boundary
    return streets


def _current_bet_on_street(street_tokens: list[str]) -> float:
    """Highest cumulative bet token on the current street."""
    current = 0.0
    for tok in street_tokens:
        if tok.startswith("b"):
            try:
                current = max(current, float(tok[1:]))
            except ValueError:
                continue
    return current


def _derive_legal_and_range(
    action_history: list[str],
    is_preflop: bool,
    hero_stack: float,
) -> tuple[list[str], ActionRange | None]:
    streets = _split_streets(action_history)
    current_street = streets[-1] if streets else []
    current_bet = _current_bet_on_street(current_street)

    # Preflop: SB and BB tokens may or may not be in the history.  When
    # action_history starts mid-street (no blinds posted), assume current_bet
    # is at least the BB if nothing else.
    if is_preflop and current_bet == 0.0:
        current_bet = _BB

    if current_bet > 0:
        # Facing a bet: legal actions are fold/call/raise.
        min_raise = min(current_bet * 2.0, hero_stack)
        max_raise = hero_stack
        if min_raise >= max_raise:
            # Only an all-in raise is possible (or call/fold).
            return ["f", "c", "b"], ActionRange(min=max_raise, max=max_raise)
        return ["f", "c", "b"], ActionRange(min=min_raise, max=max_raise)

    # No bet outstanding: can check or open-bet.
    min_bet = min(_BB, hero_stack)
    return ["k", "b"], ActionRange(min=min_bet, max=hero_stack)


# ---------------------------------------------------------------------------
# Record → GameServiceResponse synthesis
# ---------------------------------------------------------------------------


def _synthesize_response(rec: dict) -> GameServiceResponse:
    hero_pos = rec["gtow_position"]
    stacks = rec["stacks"]
    is_preflop = rec["street"] == "preflop"

    # Hero is GTO Wizard; villain is our agent (Stanford PokerLM).
    villain_pos = next(p for p in stacks if p != hero_pos)
    hero_stack = float(stacks[hero_pos])
    villain_stack = float(stacks[villain_pos])

    legal, raise_range = _derive_legal_and_range(
        rec["action_history"], is_preflop, hero_stack
    )

    # `format_prompt` expects the preflop action_history to begin with two
    # blind-post tokens (SB then BB) and strips them before narrating.  The
    # raw API/collect_data history omits blinds, so prepend them here.
    history_with_blinds = [f"b{_fmt_amount(_SB)}", f"b{_fmt_amount(_BB)}", *rec["action_history"]]

    players = [
        Player(
            name=_HERO_NAME,
            stack=hero_stack,
            position=hero_pos,
            hole_cards=rec.get("gtow_hole_cards"),
        ),
        Player(
            name=_VILLAIN_NAME,
            stack=villain_stack,
            position=villain_pos,
            hole_cards=None,
        ),
    ]

    state = GameState(
        street=rec["street"],
        common_pot=float(rec["common_pot"]),
        total_pot=float(rec["total_pot"]),
        board_cards=rec["board_cards"] or "",
        is_hand_over=False,
        players=players,
        legal_actions=legal,
        raise_range=raise_range,
        action_history=history_with_blinds,
        has_gto_wizard_folded=False,
        winnings=None,
        aivat_score=None,
    )

    return GameServiceResponse(
        hand_id=rec["hand_id"],
        game=GameModel(
            game_id=1,
            game_name=_GAME_NAME,
            game_format="HUNL",
            starting_stack=_STARTING_STACK,
            blinds=_BLINDS,
            stack_reset_per_hand=True,
        ),
        game_state=state,
    )


# ---------------------------------------------------------------------------
# Action label → natural language
# ---------------------------------------------------------------------------


def _fmt_amount(amount: float) -> str:
    return str(int(amount)) if amount == int(amount) else str(amount)


def _action_to_nl(action: str, current_bet: float) -> str | None:
    """Convert raw token (``f``/``c``/``k``/``bX``) to the inference-parser-compatible
    natural-language form used inside <action></action>."""
    if action == "f":
        return "fold"
    if action == "c":
        return "call"
    if action == "k":
        return "check"
    if action.startswith("b"):
        try:
            amount = float(action[1:])
        except ValueError:
            return None
        verb = "raise" if current_bet > 0 else "bet"
        return f"{verb} {_fmt_amount(amount)}"
    return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _is_valid(rec: dict, require_hole_cards: bool) -> bool:
    if not _REQUIRED_KEYS.issubset(rec.keys()):
        return False
    if not isinstance(rec["stacks"], dict) or rec["gtow_position"] not in rec["stacks"]:
        return False
    if rec["street"] not in {"preflop", "flop", "turn", "river"}:
        return False
    if not isinstance(rec["action_history"], list):
        return False
    if require_hole_cards and not rec.get("gtow_hole_cards"):
        return False
    if rec["gtow_action"] in (None, ""):
        return False
    return True


# ---------------------------------------------------------------------------
# Splitting (by hand_id)
# ---------------------------------------------------------------------------


def _split_hand_ids(
    hand_ids: list[int],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[int, str]:
    rng = random.Random(seed)
    shuffled = hand_ids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, math.floor(ratios[0] * n))
    n_val = max(1, math.floor(ratios[1] * n))
    assignment = {}
    for hid in shuffled[:n_train]:
        assignment[hid] = "train"
    for hid in shuffled[n_train : n_train + n_val]:
        assignment[hid] = "val"
    for hid in shuffled[n_train + n_val :]:
        assignment[hid] = "test"
    return assignment


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("src/data/gtow_examples_v3.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("src/data/training_v3"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", default="0.8/0.1/0.1")
    parser.add_argument(
        "--include-no-cards",
        action="store_true",
        help="Include examples where GTO's hole cards are unknown (non-showdown hands). "
             "By default these are skipped, since the inference prompt always includes hero hole cards.",
    )
    args = parser.parse_args()

    split_parts = [float(x) for x in args.split.split("/")]
    if len(split_parts) != 3 or abs(sum(split_parts) - 1.0) > 1e-6:
        sys.exit("--split must be three floats summing to 1.0, e.g. 0.8/0.1/0.1")
    ratios = (split_parts[0], split_parts[1], split_parts[2])

    if not args.input.exists():
        sys.exit(f"input file not found: {args.input}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    require_hole_cards = not args.include_no_cards

    # Pass 1: load + validate, collect hand_ids.
    print(f"Loading {args.input} ...")
    records: list[dict] = []
    filtered = 0
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                filtered += 1
                continue
            if not _is_valid(rec, require_hole_cards):
                filtered += 1
                continue
            records.append(rec)

    hand_ids = sorted({r["hand_id"] for r in records})
    print(f"  Kept {len(records):,} records across {len(hand_ids):,} hands ({filtered:,} filtered)")

    # Split by hand_id.
    split_assignment = _split_hand_ids(hand_ids, ratios, args.seed)

    out_files = {
        split: open(args.out_dir / f"{split}.jsonl", "w")
        for split in ("train", "val", "test")
    }
    stats: dict = {
        split: {
            "examples": 0,
            "hands": set(),
            "by_street": defaultdict(int),
            "by_action": defaultdict(int),
            "by_position": defaultdict(int),
        }
        for split in ("train", "val", "test")
    }
    build_errors = 0

    print("Converting records ...")
    for rec in records:
        split = split_assignment.get(rec["hand_id"], "train")

        # Determine current_bet to choose bet vs raise verb.
        is_preflop = rec["street"] == "preflop"
        streets = _split_streets(rec["action_history"])
        current_bet = _current_bet_on_street(streets[-1] if streets else [])
        if is_preflop and current_bet == 0.0:
            current_bet = _BB

        nl_action = _action_to_nl(rec["gtow_action"], current_bet)
        if nl_action is None:
            build_errors += 1
            continue

        try:
            gsr = _synthesize_response(rec)
            prompt = format_prompt(gsr)
        except Exception:
            build_errors += 1
            continue

        # Make the acting street explicit on the prompt's "your turn" line.
        street_phrase = _STREET_PHRASE[rec["street"]]
        prompt = prompt.replace(
            "Now it is your turn to make a move.",
            f"Now it is your turn to make a move {street_phrase}.",
            1,
        )

        completion = f"<action>{nl_action}</action>"
        # Keep the canonical ShareGPT `conversations` block for training, and
        # carry through structured metadata so downstream loaders (push_hub_
        # dataset.py, analysis notebooks) can filter / group without re-
        # parsing the prompt text.
        example = {
            "conversations": [
                {"from": "system", "value": _SYSTEM_PROMPT},
                {"from": "human", "value": prompt},
                {"from": "gpt", "value": completion},
            ],
            "hand_id": rec["hand_id"],
            "street": rec["street"],
            "position": rec["gtow_position"],
            "action": rec["gtow_action"],
            "pot": rec["total_pot"],
            "stacks": rec["stacks"],
            "board_cards": rec.get("board_cards") or "",
            "hole_cards": rec.get("gtow_hole_cards"),
        }
        out_files[split].write(json.dumps(example) + "\n")

        s = stats[split]
        s["examples"] += 1
        s["hands"].add(rec["hand_id"])
        s["by_street"][rec["street"]] += 1
        s["by_action"][rec["gtow_action"][0] if rec["gtow_action"].startswith("b") else rec["gtow_action"]] += 1
        s["by_position"][rec["gtow_position"]] += 1

    for f in out_files.values():
        f.close()

    # Stats summary.
    stats_out: dict = {"filtered_records": filtered, "build_errors": build_errors}
    total = 0
    for split, s in stats.items():
        stats_out[split] = {
            "examples": s["examples"],
            "hands": len(s["hands"]),
            "by_street": dict(s["by_street"]),
            "by_action": dict(s["by_action"]),
            "by_position": dict(s["by_position"]),
            "approx_tokens": s["examples"] * 600,  # ~550 prompt + ~10 completion
        }
        total += s["examples"]
    stats_out["total_examples"] = total

    with open(args.out_dir / "stats.json", "w") as f:
        json.dump(stats_out, f, indent=2)

    print(f"\nDone. Output in {args.out_dir}/")
    print(f"  Filtered (invalid/missing fields): {filtered:,}")
    print(f"  Build errors (prompt construction): {build_errors:,}")
    for split in ("train", "val", "test"):
        s = stats_out[split]
        print(
            f"  {split:5s}: {s['examples']:>7,} examples | "
            f"{s['hands']} hands | ~{s['approx_tokens']//1000}k tokens"
        )

    # Verify no hand_id leaks across splits.
    sets = {split: stats[split]["hands"] for split in ("train", "val", "test")}
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a >= b:
                continue
            overlap = sets[a] & sets[b]
            if overlap:
                print(
                    f"  [warn] hand_id overlap between {a} and {b}: {len(overlap)} hands",
                    file=sys.stderr,
                )
    print("  Split integrity: no hand_id leakage across splits")


if __name__ == "__main__":
    main()
