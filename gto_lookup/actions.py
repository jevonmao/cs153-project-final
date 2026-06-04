"""Action-history canonicalization + bet-size snapping.

The GTO Wizard API hands us a flat `action_history` of tokens (`f`, `c`,
`k`, `bX`) with `_` street separators. The solve database stores each spot
with a `history` of canonical tree tokens (`check`, `call`, `fold`,
`bet_<n>`, `raise_to_<n>`, `allin_<n>`) plus `deal_<card>` chance nodes.

Live bet amounts won't match the solver's discrete tree exactly, so each
live bet is snapped to the nearest tree token *at that node* (the node's
`actions` menu is the available set). The snap error is tracked so the
caller can downgrade confidence when it is large.
"""

from __future__ import annotations

import re

_BET_AMOUNT_RE = re.compile(r"(?:bet|raise_to|allin)_(\d+)")


# ── preflop ──────────────────────────────────────────────────────────────────

def split_streets(history: list[str]) -> list[list[str]]:
    """Split a GTOW action_history on `_` separators into per-street lists."""
    streets: list[list[str]] = []
    cur: list[str] = []
    for tok in history:
        if tok == "_":
            streets.append(cur)
            cur = []
        else:
            cur.append(tok)
    streets.append(cur)
    return streets


def derive_matchup(preflop: list[str]) -> str:
    """Infer SRP / 3BP / 4BP from the completed preflop action sequence.

    HU 200BB: SB acts first; a `bX` token is an open/3-bet/4-bet. Raises:
    1 -> SRP, 2 -> 3BP, 3 -> 4BP. Limped or all-in preflop is unsupported.
    """
    bets = sum(1 for t in preflop if t.startswith("b"))
    if not any(t == "c" for t in preflop):
        raise ValueError(f"preflop not closed with a call: {preflop}")
    if bets == 1:
        return "SRP"
    if bets == 2:
        return "3BP"
    if bets == 3:
        return "4BP"
    raise ValueError(f"unsupported preflop pattern ({bets} bets): {preflop}")


# ── solver action tokens ─────────────────────────────────────────────────────

def solver_token_amount(token: str) -> int | None:
    """Chip 'amount-to' encoded in a solver bet/raise/allin token, else None."""
    m = _BET_AMOUNT_RE.fullmatch(token)
    return int(m.group(1)) if m else None


def snap_live_action(live_tok: str, menu: list[str]) -> tuple[str, float]:
    """Snap one live GTOW token onto the solver `menu` for this node.

    Returns (menu_token, snap_error_chips). For non-bet actions the error is
    0.0 when the action type is on the menu; raises if the type is absent.
    """
    if live_tok == "k":
        if "check" in menu:
            return "check", 0.0
        raise KeyError(f"'check' not in menu {menu}")
    if live_tok == "c":
        if "call" in menu:
            return "call", 0.0
        raise KeyError(f"'call' not in menu {menu}")
    if live_tok == "f":
        if "fold" in menu:
            return "fold", 0.0
        raise KeyError(f"'fold' not in menu {menu}")
    if live_tok.startswith("b"):
        target = float(live_tok[1:])
        sized = [(t, solver_token_amount(t)) for t in menu]
        sized = [(t, a) for t, a in sized if a is not None]
        if not sized:
            raise KeyError(f"no bet/raise/allin actions in menu {menu}")
        best_tok, best_amt = min(sized, key=lambda ta: abs(ta[1] - target))
        return best_tok, abs(best_amt - target)
    raise ValueError(f"unknown live token {live_tok!r}")
