"""Turn/river texture matching.

Only 8 of 49 turn cards and ~6 of 48 rivers are exported per flop. When a
live runout card is not in the sampled set we substitute the most
texture-similar sampled card and flag the result APPROX.

A card's strategic texture (relative to the cards already on the board) is
dominated by: what it does to flush potential, whether it pairs the board,
and where its rank sits. The 8 sampled turns are already texture-stratified
by the solver export, so nearest-neighbour here is the intended use.
"""

from __future__ import annotations

_RANKS = "23456789TJQKA"
_RANK_VAL = {r: i + 2 for i, r in enumerate(_RANKS)}  # 2..14


def _rv(card: str) -> int:
    return _RANK_VAL[card[0]]


def card_signature(board: list[str], new_card: str) -> dict:
    """Texture signature of `new_card` landing on `board` (3 or 4 cards)."""
    board_ranks = [_rv(c) for c in board]
    board_suits = [c[1] for c in board]
    r = _rv(new_card)
    s = new_card[1]
    same_suit = board_suits.count(s)

    # flush_role: how many of `s` are on the board AFTER this card lands.
    #   0-1 -> no flush threat, 2 -> flush draw, 3 -> flush possible, 4+ -> flush likely
    flush_role = min(same_suit + 1, 4)

    pairs_board = 1 if r in board_ranks else 0
    overcard = 1 if r > max(board_ranks) else 0
    undercard = 1 if r < min(board_ranks) else 0

    # crude straight-connectivity: min rank gap to any board card
    gap = min((abs(r - br) for br in board_ranks), default=99)
    connects = 1 if gap <= 2 else 0

    return {
        "rank": r,
        "flush_role": flush_role,
        "pairs_board": pairs_board,
        "overcard": overcard,
        "undercard": undercard,
        "connects": connects,
    }


def signature_distance(a: dict, b: dict) -> float:
    """Weighted texture distance. 0 == identical texture."""
    d = 0.0
    d += 3.0 * abs(a["flush_role"] - b["flush_role"])
    d += 4.0 * abs(a["pairs_board"] - b["pairs_board"])
    d += 2.0 * abs(a["overcard"] - b["overcard"])
    d += 1.5 * abs(a["undercard"] - b["undercard"])
    d += 1.0 * abs(a["connects"] - b["connects"])
    d += 0.3 * abs(a["rank"] - b["rank"])
    return d


def nearest_card(board: list[str], live_card: str, sampled: list[str]) -> tuple[str, float]:
    """Pick the sampled card with the closest texture to `live_card`.

    Returns (chosen_card, match_quality) where match_quality is 1.0 for an
    exact hit and decays toward 0 as texture diverges.
    """
    if not sampled:
        raise ValueError("no sampled cards to match against")
    if live_card in sampled:
        return live_card, 1.0
    sig_live = card_signature(board, live_card)
    best_card = sampled[0]
    best_dist = float("inf")
    for c in sampled:
        dist = signature_distance(sig_live, card_signature(board, c))
        if dist < best_dist:
            best_dist, best_card = dist, c
    return best_card, 1.0 / (1.0 + best_dist)
