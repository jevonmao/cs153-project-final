#!/usr/bin/env python3
"""Filter the 69k partial v3 solver-CoT traces by reasoning sanity, then
assemble survivors into ShareGPT CoT format matching `training_v5_cot/train.jsonl`.

Filter rule: drop a trace if the actual made hand (computed from
hole + board) does not match the hand class the reasoning text claims.
This catches the gpt-5.2 errors discovered in the v2 audit (e.g. calling
a made straight an "open-ended straight draw" or "king-high").

Output ShareGPT records use the canonical system prompt + reasoning +
`<action>X</action>` gpt turn, same as gtow v5 CoT.

Run on the SVL cluster (where the trace shards live):

    conda activate pokerLLM
    cd /vision/u/jevon/cs153-project
    python scripts/filter_and_assemble_solver_v3_cot.py \\
        --traces-dir /vision/u/jevon/postflop-solver/data/dataset_1m_v3/traces \\
        --out-cot    researcher-api-client/src/data/training_v3_solver_cot/train.jsonl \\
        --rejects    researcher-api-client/src/data/training_v3_solver_cot/rejected.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Card / hand-class evaluation
# ---------------------------------------------------------------------------

RANK = {r: i for i, r in enumerate("23456789TJQKA", 2)}
RANK_NAME = {
    "Two": "2", "Three": "3", "Four": "4", "Five": "5", "Six": "6",
    "Seven": "7", "Eight": "8", "Nine": "9", "Ten": "T",
    "Jack": "J", "Queen": "Q", "King": "K", "Ace": "A",
}


def _ranks_suits(cards: list[str]) -> tuple[list[int], list[str]]:
    rs = [RANK[c[0].upper()] for c in cards]
    ss = [c[1].lower() for c in cards]
    return rs, ss


def _has_straight(ranks: list[int]) -> bool:
    distinct = sorted(set(ranks), reverse=True)
    if 14 in distinct:
        distinct.append(1)
    run = 1
    last = None
    for r in distinct:
        if last is not None and last - 1 == r:
            run += 1
            if run >= 5:
                return True
        else:
            run = 1
        last = r
    return False


def made_hand_class(cards: list[str]) -> str:
    """Return one of: high_card / pair / two_pair / trips / straight /
    flush / full_house / quads / straight_flush.
    """
    ranks, suits = _ranks_suits(cards)
    rc = Counter(ranks)
    sc = Counter(suits)

    flush_suit = None
    for s, n in sc.items():
        if n >= 5:
            flush_suit = s
            break
    is_flush = flush_suit is not None

    is_straight = _has_straight(ranks)

    is_sf = False
    if flush_suit:
        suited_ranks = [RANK[c[0].upper()] for c in cards if c[1].lower() == flush_suit]
        if _has_straight(suited_ranks):
            is_sf = True

    counts = sorted(rc.values(), reverse=True)
    is_quads = counts[0] >= 4
    is_fh = counts[0] >= 3 and len(counts) > 1 and counts[1] >= 2
    is_trips = counts[0] >= 3
    pair_groups = [v for v in counts if v >= 2]
    is_2p = len(pair_groups) >= 2
    is_pair = counts[0] >= 2

    if is_sf:        return "straight_flush"
    if is_quads:     return "quads"
    if is_fh:        return "full_house"
    if is_flush:     return "flush"
    if is_straight:  return "straight"
    if is_trips:     return "trips"
    if is_2p:        return "two_pair"
    if is_pair:      return "pair"
    return "high_card"


# Phrases the gpt-5.2 teacher uses to assert a hand class.  Each maps to
# the canonical made_hand_class label it implies.  We only flag a record
# when the reasoning makes a clear hand-class CLAIM (e.g. "you have...",
# "you arrive at the river with...", "your hand is...") that contradicts
# the actual cards.  Generic drawing language ("draw to a straight") is
# only treated as a claim of NOT-YET-MADE when the actual hand is at
# least a straight — that's the specific class of error we audited.
_DRAW_PATTERNS = [
    r"\bopen[- ]ended straight draw\b",
    r"\bOESD\b",
    r"\bgutshot\b",
    r"\bgut[- ]shot\b",
    r"\binside straight draw\b",
    r"\bopen[- ]ender\b",
    r"\bmissed straight draw\b",
    r"\bdraw to a straight\b",
    r"\bdrawing to a straight\b",
]

_KING_HIGH = re.compile(r"\bking[- ]high\b", re.IGNORECASE)
_QUEEN_HIGH = re.compile(r"\bqueen[- ]high\b", re.IGNORECASE)
_HIGH_CARD_LINE = re.compile(r"\b(?:high card|just a king|just an ace|just a queen|no pair)\b", re.IGNORECASE)

_PAIR_CLAIM = re.compile(r"\b(?:top pair|middle pair|bottom pair|second pair|a pair of|just a pair)\b", re.IGNORECASE)
_TWO_PAIR_CLAIM = re.compile(r"\btwo[- ]pair\b", re.IGNORECASE)
_TRIPS_CLAIM = re.compile(r"\b(?:trips|three of a kind|a set\b)", re.IGNORECASE)
_STRAIGHT_CLAIM = re.compile(r"\b(?:a |made |the )?straight\b(?! draw| flush)", re.IGNORECASE)
_FLUSH_CLAIM = re.compile(r"\b(?:a |made |the )?flush\b(?! draw)", re.IGNORECASE)
_FH_CLAIM = re.compile(r"\b(?:full house|boat)\b", re.IGNORECASE)


def reasoning_violates_hand_class(reasoning: str, actual: str) -> str | None:
    """Return a short violation reason if the reasoning text plainly
    contradicts the actual made-hand class, else None.

    Conservative: only fires on clear contradictions, not on
    ambiguous language. We're trying to catch dramatic errors (the
    "made straight called King-high" kind), not legitimate hedging.
    """
    text = reasoning

    # Case 1: actual >= straight but text says straight draw / high-card
    if actual in ("straight", "flush", "full_house", "quads", "straight_flush"):
        for pat in _DRAW_PATTERNS:
            if re.search(pat, text, re.IGNORECASE):
                return f"actual={actual} but reasoning cites straight-draw language"
        if _HIGH_CARD_LINE.search(text):
            return f"actual={actual} but reasoning calls it high-card / 'no pair'"
        if actual == "straight" or actual == "straight_flush":
            # be lax on flush+straight-draw combos: only flag if NO
            # mention of a made straight/flush alongside the draw
            if _KING_HIGH.search(text) and not _STRAIGHT_CLAIM.search(text) and not _FLUSH_CLAIM.search(text):
                return f"actual={actual} but reasoning calls it king-high"
            if _QUEEN_HIGH.search(text) and not _STRAIGHT_CLAIM.search(text) and not _FLUSH_CLAIM.search(text):
                return f"actual={actual} but reasoning calls it queen-high"

    # Case 2: actual is a pair and text claims a straight / flush / set
    if actual == "pair":
        if _STRAIGHT_CLAIM.search(text) and "straight draw" not in text.lower():
            return "actual=pair but reasoning claims made straight"
        if _FLUSH_CLAIM.search(text) and "flush draw" not in text.lower():
            return "actual=pair but reasoning claims made flush"
        if _TRIPS_CLAIM.search(text):
            return "actual=pair but reasoning claims trips/set"
        if _FH_CLAIM.search(text):
            return "actual=pair but reasoning claims full house"

    # Case 3: actual is high_card and text claims a made pair+
    if actual == "high_card":
        if _PAIR_CLAIM.search(text) or _TWO_PAIR_CLAIM.search(text):
            return "actual=high_card but reasoning claims pair/two-pair"
        if _STRAIGHT_CLAIM.search(text) and "straight draw" not in text.lower():
            return "actual=high_card but reasoning claims made straight"

    return None


# ---------------------------------------------------------------------------
# ShareGPT assembly
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a specialist in playing Heads Up No Limit Texas Holdem. "
    "Respond with your action wrapped in <action></action> tags."
)


def assemble_record(trace: dict) -> dict | None:
    """Convert a solver trace record to ShareGPT CoT shape, mirroring
    `training_v5_cot/train.jsonl`. Returns None if malformed.
    """
    scenario = trace.get("scenario")
    reasoning = trace.get("reasoning")
    gold = trace.get("gold_action")
    if not scenario or not reasoning or not gold:
        return None

    gpt_turn = f"{reasoning.rstrip()}\n\n<action>{gold}</action>"

    meta = trace.get("metadata", {})
    return {
        "conversations": [
            {"from": "system", "value": _SYSTEM_PROMPT},
            {"from": "human",  "value": scenario},
            {"from": "gpt",    "value": gpt_turn},
        ],
        "hand_id":     None,
        "street":      meta.get("street"),
        "position":    meta.get("to_act"),
        "board_cards": meta.get("board"),
        "hole_cards":  meta.get("hero_hand"),
        "source":      "solver_v3",
        "matchup":     meta.get("matchup"),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-dir", required=True, type=Path)
    ap.add_argument("--out-cot",    required=True, type=Path)
    ap.add_argument("--rejects",    required=True, type=Path)
    ap.add_argument("--shard-glob", default="shard_*_of_20.jsonl")
    args = ap.parse_args()

    args.out_cot.parent.mkdir(parents=True, exist_ok=True)
    args.rejects.parent.mkdir(parents=True, exist_ok=True)

    n_total = n_assembled = n_rejected_card_parse = n_rejected_violation = 0
    reject_reasons: Counter = Counter()
    by_made_actual: Counter = Counter()

    shards = sorted(args.traces_dir.glob(args.shard_glob))
    if not shards:
        print(f"No shards matched {args.traces_dir}/{args.shard_glob}", file=sys.stderr)
        return 2

    with open(args.out_cot, "w") as f_out, open(args.rejects, "w") as f_rej:
        for shard in shards:
            for line in open(shard):
                if not line.strip():
                    continue
                rec = json.loads(line)
                n_total += 1
                if not rec.get("ok"):
                    n_rejected_card_parse += 1
                    reject_reasons["not_ok"] += 1
                    continue

                meta = rec.get("metadata", {})
                hero = meta.get("hero_hand", "")
                board = meta.get("board", "")
                # hero is 4 chars (2 cards), board is 6-10 chars (3-5 cards)
                if len(hero) != 4 or len(board) < 6 or len(board) > 10:
                    n_rejected_card_parse += 1
                    reject_reasons["bad_cards"] += 1
                    f_rej.write(json.dumps({"reason": "bad_cards", "ex_idx": rec.get("ex_idx")}) + "\n")
                    continue
                try:
                    hole_cards = [hero[:2], hero[2:]]
                    board_cards = [board[i:i + 2] for i in range(0, len(board), 2)]
                    actual = made_hand_class(hole_cards + board_cards)
                except (KeyError, ValueError) as exc:
                    n_rejected_card_parse += 1
                    reject_reasons["eval_error"] += 1
                    f_rej.write(json.dumps({"reason": f"eval_error:{exc}", "ex_idx": rec.get("ex_idx")}) + "\n")
                    continue

                by_made_actual[actual] += 1
                violation = reasoning_violates_hand_class(rec.get("reasoning", ""), actual)
                if violation:
                    n_rejected_violation += 1
                    reject_reasons[violation] += 1
                    f_rej.write(json.dumps({
                        "reason": violation, "ex_idx": rec.get("ex_idx"),
                        "actual": actual, "hole": hero, "board": board,
                        "reasoning_head": rec.get("reasoning", "")[:200],
                    }) + "\n")
                    continue

                assembled = assemble_record(rec)
                if assembled is None:
                    reject_reasons["malformed"] += 1
                    continue
                f_out.write(json.dumps(assembled) + "\n")
                n_assembled += 1

    print(f"total traces seen:    {n_total}", file=sys.stderr)
    print(f"rejected (card parse):{n_rejected_card_parse}", file=sys.stderr)
    print(f"rejected (violation): {n_rejected_violation}", file=sys.stderr)
    print(f"assembled:            {n_assembled}", file=sys.stderr)
    print(f"keep rate:            {100*n_assembled/max(n_total,1):.2f}%", file=sys.stderr)
    print("\nactual made-hand distribution (audited spots):", file=sys.stderr)
    for k, v in by_made_actual.most_common():
        print(f"  {k:14s} {v:8d}", file=sys.stderr)
    print("\ntop reject reasons:", file=sys.stderr)
    for k, v in reject_reasons.most_common(20):
        print(f"  {v:6d}  {k}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
