#!/usr/bin/env python3
"""Rewrite solver SFT prompts into the gtow `format_prompt(gsr)` distribution.

Six transformations applied per prompt, all from text alone (no API state):

1. Delete the `GTO SOLVER CONTEXT:` block.
2. Replace the closing instruction sentence.
3. Rebuild the legal-actions line into gtow categorical form (`check, bet/raise.`
   ordered k,c,f,b), with the gtow-style bet-range line whose `min` follows
   `prepare_training_data.py:118-128`:
     - first-to-act (no bet on current street): min = 100 (1 BB)
     - facing a bet of X:                       min = min(2X, stack)
4. Rewrite preflop narrative from the 3 fixed solver matchups to gtow form
   with chip amounts (250 / 1000 / 2500), present tense, Oxford comma.
5. Rewrite each postflop board narrative line (flop/turn/river):
     - flop: 3-card list -> Oxford comma (`A, B, and C`)
     - past->present tense, drop the `to` from raises:
         checked -> check, called -> call,
         `raised to N chips` -> `raise N chips`,
         `went all-in (N chips)` -> `bet/raise N chips` (depending on prior bet)
     - join action list with Oxford comma (`a, b, and c`)
6. (no-op) positions line and turn-line street suffix are LEFT as-is —
   gtow keeps "BB, SB" order and the "on the flop/turn/river" suffix.

Input: solver SFT JSONL ({prompt, response, metadata}).
Output: same schema, prompt rewritten.

Usage:
    python scripts/strip_solver_sft_equity.py \\
        --in  /tmp/solver_smoke/sample_150.jsonl \\
        --out /tmp/solver_smoke/sample_150_stripped.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# (1) equity block
# ---------------------------------------------------------------------------

_CTX_RE = re.compile(
    r"\n\nGTO SOLVER CONTEXT:\n"
    r"Your equity: [^\n]+\n"
    r"Your EV: [^\n]+\n"
    r"Range advantage: [^\n]+\n"
    r"Nut advantage: [^\n]+\n"
    r"OOP range: [^\n]+\n"
    r"IP  range: [^\n]+"
)

# ---------------------------------------------------------------------------
# (2) closing sentence
# ---------------------------------------------------------------------------

_CLOSING_RE = re.compile(
    r"^Decide on an action based on the strength of your hand and the GTO solver context above\. Do not explain your answer\.$",
    re.MULTILINE,
)
_GTOW_CLOSING = (
    "Decide on an action based on the strength of your hand on this board, "
    "your position, and actions before you. Do not explain your answer."
)

# ---------------------------------------------------------------------------
# (3) legal actions + bet-range
# ---------------------------------------------------------------------------

_LEGAL_LINE_RE = re.compile(r"^Legal actions: ([^\n]+)\.$", re.MULTILINE)
_STACK_RE = re.compile(r"^Your current stack: (\d+) chips\.$", re.MULTILINE)
_TURN_LINE_RE = re.compile(r"^Now it is your turn to make a move on the (flop|turn|river)\.$", re.MULTILINE)

_BB = 100  # HUNL 200BB


def _categorical_legal(parts: list[str]) -> tuple[list[str], bool]:
    """Return (gtow-ordered token list, has_bet/raise)."""
    has_check = has_call = has_fold = has_bet = False
    for p in parts:
        if p == "check":
            has_check = True
        elif p == "call":
            has_call = True
        elif p == "fold":
            has_fold = True
        elif re.fullmatch(r"(bet|raise|all-in) \d+", p):
            has_bet = True
        else:
            raise ValueError(f"Unknown legal-action token: {p!r}")
    out = []
    if has_check: out.append("check")
    if has_call:  out.append("call")
    if has_fold:  out.append("fold")
    if has_bet:   out.append("bet/raise")
    return out, has_bet


def _bet_range_for_spot(prompt: str, stack: int) -> tuple[int, int]:
    """Compute gtow (min_bet, max_bet) for the active street."""
    turn_m = _TURN_LINE_RE.search(prompt)
    if not turn_m:
        raise ValueError("no 'Now it is your turn' line")
    active_street = turn_m.group(1)

    # Find the active-street narrative line: `The {street} comes ... .`
    street_line_re = re.compile(rf"^The {active_street} comes [^\n]+$", re.MULTILINE)
    m = street_line_re.search(prompt)
    if not m:
        raise ValueError(f"no '{active_street}' narrative line")
    line = m.group(0)

    # Extract actions section, if any
    am = re.match(rf"^The {active_street} comes .+?(, then (.+))?\.$", line)
    actions_str = am.group(2) if am and am.group(2) else None

    current_bet = 0
    if actions_str:
        for act in actions_str.split(","):
            act = act.strip()
            if mm := re.match(r"(?:BB|SB) (?:bet |raised to |went all-in \()(\d+)", act):
                current_bet = int(mm.group(1))
            # check/call don't change current_bet on the current street

    if current_bet == 0:
        return min(_BB, stack), stack
    return min(2 * current_bet, stack), stack


def _rewrite_legal_section(prompt: str) -> str:
    stack_m = _STACK_RE.search(prompt)
    if not stack_m:
        raise ValueError("no 'Your current stack:' line")
    stack = int(stack_m.group(1))

    def _sub(m: re.Match) -> str:
        parts = [p.strip() for p in m.group(1).split(",")]
        gtow_tokens, has_bet = _categorical_legal(parts)
        line = f"Legal actions: {', '.join(gtow_tokens)}."
        if has_bet:
            bet_min, bet_max = _bet_range_for_spot(prompt, stack)
            line += (
                f"\nIf you bet or raise, the amount must be between {bet_min} "
                f"and {bet_max} chips (your stack is {stack} chips)."
            )
        return line

    return _LEGAL_LINE_RE.sub(_sub, prompt, count=1)


# ---------------------------------------------------------------------------
# (4) preflop narrative
# ---------------------------------------------------------------------------

# Solver's 3 fixed matchup preflop summaries → gtow-style form.
# Amounts derived from CLAUDE.md effective-stack table:
#   SRP: pot 500  -> each in 250  -> open 250, BB call
#   3BP: pot 2000 -> each in 1000 -> open 250, 3-bet 1000, SB call
#   4BP: pot 5000 -> each in 2500 -> open 250, 3-bet 1000, 4-bet 2500, BB call
_PREFLOP_MAP = {
    "Before the flop, SB raised, BB called.":
        "Before the flop, SB raise 250 chips, and BB call.",
    "Before the flop, SB raised, BB raised, SB called.":
        "Before the flop, SB raise 250 chips, BB raise 1000 chips, and SB call.",
    "Before the flop, SB raised, BB raised, SB raised, BB called.":
        "Before the flop, SB raise 250 chips, BB raise 1000 chips, SB raise 2500 chips, and BB call.",
}


def _rewrite_preflop(prompt: str) -> str:
    for src, dst in _PREFLOP_MAP.items():
        if src in prompt:
            return prompt.replace(src, dst, 1)
    return prompt  # unchanged if no match (shouldn't happen for SRP/3BP/4BP)


# ---------------------------------------------------------------------------
# (5) board narrative (flop / turn / river)
# ---------------------------------------------------------------------------

_BOARD_LINE_RE = re.compile(r"^The (flop|turn|river) comes (.+?)(?:, then (.+))?\.$", re.MULTILINE)


def _oxford_join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]}, and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _rewrite_action(actor: str, phrase: str, current_bet: int) -> tuple[str, int]:
    """(rewritten action phrase, updated current_bet)."""
    if phrase == "checked":
        return f"{actor} check", current_bet
    if phrase == "called":
        return f"{actor} call", current_bet
    if m := re.fullmatch(r"bet (\d+) chips", phrase):
        amt = int(m.group(1))
        return f"{actor} bet {amt} chips", amt
    if m := re.fullmatch(r"raised to (\d+) chips", phrase):
        amt = int(m.group(1))
        return f"{actor} raise {amt} chips", amt
    if m := re.fullmatch(r"went all-in \((\d+) chips\)", phrase):
        amt = int(m.group(1))
        verb = "bet" if current_bet == 0 else "raise"
        return f"{actor} {verb} {amt} chips", amt
    raise ValueError(f"Unknown solver action phrase: {phrase!r}")


def _rewrite_board_line(m: re.Match) -> str:
    street = m.group(1)
    cards_str = m.group(2)
    actions_str = m.group(3)

    # Cards: Oxford join for 3 cards (flop); pass-through for 1 (turn/river)
    cards = [c.strip() for c in cards_str.split(",")]
    cards_out = _oxford_join(cards)

    if not actions_str:
        return f"The {street} comes {cards_out}."

    # Actions: split by ", " then parse each "{actor} {phrase}"
    raw_parts = [p.strip() for p in actions_str.split(",")]
    rewritten: list[str] = []
    current_bet = 0
    for p in raw_parts:
        am = re.match(r"^(BB|SB) (.+)$", p)
        if not am:
            raise ValueError(f"Cannot parse action: {p!r}")
        actor, phrase = am.group(1), am.group(2)
        new_action, current_bet = _rewrite_action(actor, phrase, current_bet)
        rewritten.append(new_action)

    return f"The {street} comes {cards_out}, then {_oxford_join(rewritten)}."


def _rewrite_board(prompt: str) -> str:
    return _BOARD_LINE_RE.sub(_rewrite_board_line, prompt)


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------

def rewrite_prompt(prompt: str) -> str:
    new = _CTX_RE.sub("", prompt)           # (1)
    new = _CLOSING_RE.sub(_GTOW_CLOSING, new)  # (2)
    new = _rewrite_legal_section(new)       # (3) — must run before board rewrite (reads original active street)
    new = _rewrite_preflop(new)             # (4)
    new = _rewrite_board(new)               # (5)
    return new


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, type=Path)
    ap.add_argument("--out", dest="out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    n_in = n_out = 0
    leak_terms = ["GTO SOLVER CONTEXT", "Your equity:", "Your EV:",
                  "Range advantage:", "Nut advantage:", "range_eq",
                  "and the GTO solver context above",
                  "SB raised,", "BB raised,", "SB called.", "BB called.",
                  "SB checked", "BB checked",
                  "raised to ", "went all-in"]
    leaks: dict[str, int] = {t: 0 for t in leak_terms}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.inp) as fin, open(args.out, "w") as fout:
        for line in fin:
            if not line.strip():
                continue
            n_in += 1
            if args.limit and n_in > args.limit:
                break
            rec = json.loads(line)
            rec["prompt"] = rewrite_prompt(rec["prompt"])
            for t in leak_terms:
                if t in rec["prompt"]:
                    leaks[t] += 1
            fout.write(json.dumps(rec) + "\n")
            n_out += 1

    print(f"in={n_in}  out={n_out}", file=sys.stderr)
    print("leak-check (should all be 0):", file=sys.stderr)
    for t, c in leaks.items():
        print(f"  {c:6d}  {t!r}", file=sys.stderr)
    return 0 if all(v == 0 for v in leaks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
