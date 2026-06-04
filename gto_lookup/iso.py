"""Suit-isomorphic flop canonicalization.

The solve database stores the 1755 strategically-distinct flops (suit
relabelled into a canonical frame — verified: board filenames only ever use
suits c,d,h, never s). Every one of the 22,100 real flops maps exactly onto
a canonical class by relabelling suits, so flop coverage is 100%.

`canonical_flop` returns the canonical card list AND the suit permutation
used. The SAME permutation must be applied to the hero's hole cards and to
any turn/river cards so the per-combo lookup stays in the solve's frame.

For boards with suit symmetry (e.g. 2c2d2h) several permutations are valid;
we pick one deterministically. That is safe: a symmetric board has a
symmetric solve, so every valid permutation maps the hero hand onto a combo
with identical strategy.
"""

from __future__ import annotations

import itertools

_RANKS = "23456789TJQKA"
_SUITS = "cdhs"
_RANK_VAL = {r: i for i, r in enumerate(_RANKS)}
_SUIT_VAL = {s: i for i, s in enumerate(_SUITS)}

_ALL_SUIT_PERMS = list(itertools.permutations(_SUITS))


def _card_key(card: str) -> tuple[int, int]:
    return (_RANK_VAL[card[0]], _SUIT_VAL[card[1]])


def sort_cards(cards: list[str]) -> list[str]:
    """Rank-ascending, then suit c<d<h<s — matches the dataset filename order."""
    return sorted(cards, key=_card_key)


def canonical_flop(flop: list[str]) -> tuple[list[str], dict[str, str]]:
    """Return (canonical_flop_sorted, suit_perm).

    `suit_perm` maps every original suit to its canonical label and must be
    applied to hole / turn / river cards for a consistent lookup.
    """
    if len(flop) != 3:
        raise ValueError(f"flop must be 3 cards, got {flop!r}")
    best_key: str | None = None
    best_cards: list[str] = []
    best_perm: dict[str, str] = {}
    for perm in _ALL_SUIT_PERMS:
        smap = {orig: new for orig, new in zip(_SUITS, perm)}
        relabelled = sort_cards([c[0] + smap[c[1]] for c in flop])
        key = "".join(relabelled)
        if best_key is None or key < best_key:
            best_key, best_cards, best_perm = key, relabelled, smap
    return best_cards, best_perm


def apply_perm(cards: list[str], suit_perm: dict[str, str]) -> list[str]:
    """Relabel a list of cards through a suit permutation."""
    return [c[0] + suit_perm[c[1]] for c in cards]


def canonicalize(board: list[str], hole: list[str]) -> dict:
    """Canonicalize a full board (3-5 cards) + hero hole cards.

    Returns dict with:
      flop          — canonical 3-card flop (sorted)
      board_rest    — canonical turn/river cards (0-2), in dealt order
      hole          — canonical hero hole cards
      suit_perm     — the permutation applied
      board_key     — "".join(flop), the solve-file board token
    """
    flop_canon, perm = canonical_flop(board[:3])
    rest = apply_perm(board[3:], perm)
    hole_canon = apply_perm(hole, perm)
    return {
        "flop": flop_canon,
        "board_rest": rest,
        "hole": hole_canon,
        "suit_perm": perm,
        "board_key": "".join(flop_canon),
    }
