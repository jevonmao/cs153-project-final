"""Roll a GTO Wizard decision record back to its PRE-action game state.

THE BUG THIS EXISTS FOR
-----------------------
`collect_data.py` observes the GTOWizard API. For each GTO Wizard decision,
the pot/stacks it can snapshot are POST-action — they already include the
chips GTOW just committed. Training on that snapshot leaks the label: the
model learns `(pot, stack) -> action` and never has to read hole cards. The
first v1 LoRA collapsed to folding ~90% of hands because of this. See the
project memory note `finetune-post-action-state-leakage`.

THE FIX
-------
`to_pre_action_state` reverses GTOW's own action increment so `total_pot`
and `stacks` reflect the moment BEFORE the decision — matching exactly what
the live API serves at inference time.

It is applied in two places:
  * `collect_data.py`                  — at generation time (new data is
                                          correct from the start)
  * `scripts/fix_post_action_drift.py` — to already-collected
                                          `gtow_examples.jsonl`

`common_pot` is intentionally NOT rolled back: the training prompt
(`prompt_formatter.format_prompt`) reads `total_pot`, not `common_pot`, so it
has no effect on the supervision signal.
"""

from __future__ import annotations

_SB = 50.0
_BB = 100.0


def split_streets(action_history: list[str]) -> list[list[str]]:
    """Split a flat action history on `_` separators into per-street lists."""
    streets: list[list[str]] = []
    current: list[str] = []
    for tok in action_history:
        if tok == "_":
            streets.append(current)
            current = []
        else:
            current.append(tok)
    streets.append(current)
    return streets


def _committed_per_player(action_history: list[str], is_preflop: bool) -> dict[str, float]:
    """How much each player has committed on the CURRENT street.

    HU action order: preflop SB→BB, postflop BB→SB. Preflop seeds the blinds.
    """
    order = ["SB", "BB"] if is_preflop else ["BB", "SB"]
    current_street = split_streets(action_history)[-1]

    committed: dict[str, float] = {"SB": 0.0, "BB": 0.0}
    if is_preflop:
        committed["SB"] = _SB
        committed["BB"] = _BB

    pos_idx = 0
    active = set(order)
    current_bet = _BB if is_preflop else 0.0

    for token in current_street:
        if not active:
            break
        actor = order[pos_idx % len(order)]
        while actor not in active:
            pos_idx += 1
            actor = order[pos_idx % len(order)]

        if token == "f":
            active.discard(actor)
            pos_idx += 1
        elif token == "k":
            pos_idx += 1
        elif token == "c":
            committed[actor] = current_bet
            pos_idx += 1
        elif token.startswith("b"):
            amount = float(token[1:])
            committed[actor] = amount
            current_bet = max(current_bet, amount)
            pos_idx += 1
        else:
            raise ValueError(f"unexpected action token: {token!r}")

    return committed


def _current_bet_on_street(action_history: list[str], is_preflop: bool) -> float:
    """Highest cumulative bet facing a player on the current street."""
    current_street = split_streets(action_history)[-1]
    cur = _BB if is_preflop else 0.0
    for tok in current_street:
        if tok.startswith("b"):
            cur = max(cur, float(tok[1:]))
    return cur


def _action_increment(action: str, hero_committed: float, current_bet: float) -> float:
    """Chips the hero adds to the pot by taking `action`."""
    if action in ("f", "k"):
        return 0.0
    if action == "c":
        return max(0.0, current_bet - hero_committed)
    if action.startswith("b"):
        target = float(action[1:])
        return max(0.0, target - hero_committed)
    raise ValueError(f"unexpected action: {action!r}")


def to_pre_action_state(rec: dict) -> dict:
    """Return a copy of `rec` with `total_pot`/`stacks` rolled back to PRE-action.

    `rec` must carry: `street`, `gtow_position`, `gtow_action`,
    `action_history`, `stacks` (dict position->chips), `total_pot`.

    Raises ValueError if the rollback yields an impossible state (negative
    pot) — that signals a malformed record the caller should drop.
    """
    is_preflop = rec["street"] == "preflop"
    hero = rec["gtow_position"]

    committed = _committed_per_player(rec["action_history"], is_preflop)
    current_bet = _current_bet_on_street(rec["action_history"], is_preflop)
    inc = _action_increment(rec["gtow_action"], committed[hero], current_bet)

    out = dict(rec)
    out["stacks"] = {pos: float(stk) for pos, stk in rec["stacks"].items()}
    out["stacks"][hero] = out["stacks"][hero] + inc
    out["total_pot"] = float(rec["total_pot"]) - inc

    if out["total_pot"] < 0:
        raise ValueError(
            f"pre-action total_pot went negative ({out['total_pot']}) "
            f"for hand {rec.get('hand_id')} — malformed record"
        )
    return out
