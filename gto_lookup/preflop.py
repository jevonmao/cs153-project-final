"""Preflop GTO range lookup for HU 200BB.

This is the preflop counterpart to the postflop `gto_lookup.lookup.GtoLookup`.
The v4 LLM was trained **postflop-only** by design — the training sbatch notes
"LLM doesn't need preflop (range chart handles it)". This module *is* that
range chart: given a hand and the preflop situation, it returns the
game-theory-optimal action frequencies and the recommended action.

Data source: `gto_lookup/data/hu_200bb_ranges.txt` (copied verbatim from the
postflop-solver repo, `data/hu_200bb_ranges.txt`). Five spots are covered:

    SB_FIRST_ACTION   SB's first decision (open / limp / fold)
    BB_VS_SB_RAISE    BB facing an SB open (3bet / call / fold)
    SB_VS_BB_3BET     SB facing a BB 3bet (4bet / call / fold)
    BB_VS_SB_4BET     BB facing an SB 4bet (5bet / call / fold)
    BB_VS_SB_LIMP     BB facing an SB limp (raise / check)

Any other preflop node (limp-then-raise lines, 5bet+ wars) is UNCOVERED and
the lookup returns `covered=False` so the caller can fall back to judgement.

Combo notation matches the file exactly: two cards, **higher rank first**;
for a pair, the **higher suit first** in the order c<d<h<s (so s>h>d>c). E.g.
`Kh5c`, `AcKd`, `2d2c`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_DATA_FILE = Path(__file__).with_name("data") / "hu_200bb_ranges.txt"

_RANKS = "23456789TJQKA"
_SUITS = "cdhs"
_RANK_VAL = {r: i for i, r in enumerate(_RANKS)}
_SUIT_VAL = {s: i for i, s in enumerate(_SUITS)}

# The five spots the range chart covers, and how each spot's three solver
# action labels (RAISE/CALL/FOLD) translate to the dataset's action *class*.
# CALL means "check" only in the limp spot (BB already closed the action with
# the option to check); everywhere else CALL puts chips in to continue.
_SPOTS = ("SB_FIRST_ACTION", "BB_VS_SB_RAISE", "SB_VS_BB_3BET",
          "BB_VS_SB_4BET", "BB_VS_SB_LIMP")

# action label -> dataset action class, per spot.
_CALL_IS_CHECK = {"BB_VS_SB_LIMP"}

# Standard sizings (cumulative chips, 50/100 blinds, 20000 stacks) used to fill
# in a concrete amount when the recommended action is RAISE. Derived from the
# modal gold raise size per spot in the v4 SFT preflop data; see
# scripts/preflop_tool_validate.py --dump-sizes.
_RAISE_SIZE_CHIPS = {
    "SB_FIRST_ACTION": 225,   # open to 2.25bb  (modal 225)
    "BB_VS_SB_RAISE": 800,    # 3bet            (modal 800)
    "SB_VS_BB_3BET": 1400,    # 4bet            (modal 1400)
    "BB_VS_SB_4BET": 4500,    # 5bet            (modal 4500)
    "BB_VS_SB_LIMP": 350,     # raise over limp (modal 350)
}


# ---------------------------------------------------------------------------
# Card / combo canonicalization
# ---------------------------------------------------------------------------

_CARD_RE = re.compile(r"^([2-9TJQKA])([cdhs])$")

# Word-form ranks/suits so the tool tolerates the prompt's English holding
# description ("King of Heart and Five of Club") as well as shorthand.
_WORD_RANK = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "T", "jack": "J",
    "queen": "Q", "king": "K", "ace": "A",
}
_WORD_SUIT = {
    "club": "c", "clubs": "c", "diamond": "d", "diamonds": "d",
    "heart": "h", "hearts": "h", "spade": "s", "spades": "s",
}


def _card_sort_key(card: str) -> tuple[int, int]:
    return (_RANK_VAL[card[0]], _SUIT_VAL[card[1]])


def combo_key(cards: list[str]) -> str:
    """Canonical combo string matching the range file: higher card first.

    Ordering is by (rank, suit) descending, suit order c<d<h<s. Raises
    ValueError on malformed input.
    """
    if len(cards) != 2:
        raise ValueError(f"need exactly 2 cards, got {cards!r}")
    norm = []
    for c in cards:
        c = c.strip()
        c = c[0].upper() + c[1].lower() if len(c) == 2 else c
        if not _CARD_RE.match(c):
            raise ValueError(f"bad card {c!r}")
        norm.append(c)
    return "".join(sorted(norm, key=_card_sort_key, reverse=True))


def parse_hand(text: str) -> str:
    """Parse a hand into a canonical combo key, tolerantly.

    Accepts shorthand ("Kh5c", "kh 5c", "Kh,5c") and the prompt's English
    form ("King of Heart and Five of Club"). Raises ValueError if two cards
    cannot be recovered.
    """
    text = text.strip()

    # Tolerate "10" for ten (e.g. "Kh10c"); hands carry no other digits.
    text = re.sub(r"10", "T", text)

    # 1) shorthand: find rank+suit tokens.
    shorthand = re.findall(r"([2-9TtJjQqKkAa])\s*([cdhsCDHS])", text)
    if len(shorthand) >= 2:
        cards = [r.upper() + s.lower() for r, s in shorthand[:2]]
        return combo_key(cards)

    # 2) English: "<Rank> of <Suit>" pairs.
    cards = []
    for m in re.finditer(r"([A-Za-z]+)\s+of\s+([A-Za-z]+)", text):
        rank = _WORD_RANK.get(m.group(1).lower())
        suit = _WORD_SUIT.get(m.group(2).lower())
        if rank and suit:
            cards.append(rank + suit)
    if len(cards) >= 2:
        return combo_key(cards[:2])

    raise ValueError(f"could not parse a 2-card hand from {text!r}")


# ---------------------------------------------------------------------------
# Spot classification
# ---------------------------------------------------------------------------

def parse_action_sequence(facing: str) -> list[str]:
    """Extract the ordered preflop action *types* from a facing string.

    "SB raise 225 chips, and BB raise 350 chips" -> ['raise', 'raise']
    "SB call"                                     -> ['call']
    ""                                            -> []

    Blind posts are not part of the GTOW narrative and are ignored. Only the
    voluntary actions (raise / call) are extracted, in order.
    """
    seq = []
    for m in re.finditer(r"\b(raise|bet|call|limp|check)\b", facing.lower()):
        tok = m.group(1)
        if tok in ("bet", "raise"):
            seq.append("raise")
        elif tok == "limp":
            seq.append("call")
        elif tok == "check":
            seq.append("call")
        else:
            seq.append("call")
    return seq


def classify_spot(position: str, facing: str) -> str | None:
    """Map (hero position, facing description) onto a covered range spot.

    Returns one of `_SPOTS`, or None if the node is not covered by the chart
    (limp-raise lines, 5bet+ wars, hero already closed action, etc.).
    """
    pos = position.strip().upper()
    seq = parse_action_sequence(facing)

    if pos == "SB":
        if seq == []:
            return "SB_FIRST_ACTION"
        if seq == ["raise", "raise"]:
            return "SB_VS_BB_3BET"
        return None
    if pos == "BB":
        if seq == ["raise"]:
            return "BB_VS_SB_RAISE"
        if seq == ["call"]:
            return "BB_VS_SB_LIMP"
        if seq == ["raise", "raise", "raise"]:
            return "BB_VS_SB_4BET"
        return None
    return None


# ---------------------------------------------------------------------------
# Range table
# ---------------------------------------------------------------------------

@dataclass
class PreflopResult:
    """Outcome of a preflop GTO lookup for one combo at one spot."""
    spot: str
    hand: str
    covered: bool
    in_range: bool
    # raw solver frequencies for this combo, keys in {raise, call, fold}.
    frequencies: dict[str, float] = field(default_factory=dict)
    # recommended dataset action class: raise | call | check | fold
    action: str | None = None
    # concrete cumulative chip amount when action == raise (else None).
    amount_chips: int | None = None
    note: str = ""

    def to_tool_json(self) -> dict:
        """Compact JSON payload to feed back to the LLM."""
        d = {
            "spot": self.spot,
            "hand": self.hand,
            "covered": self.covered,
            "recommended_action": self.action,
        }
        if self.amount_chips is not None:
            d["raise_to_chips"] = self.amount_chips
        if self.frequencies:
            d["frequencies"] = {k: round(v, 4) for k, v in self.frequencies.items()}
        if self.note:
            d["note"] = self.note
        return d


class PreflopGto:
    """Parsed HU 200BB preflop range chart with per-combo lookup."""

    def __init__(self, data_file: str | Path | None = None):
        self.path = Path(data_file) if data_file else _DATA_FILE
        if not self.path.exists():
            raise FileNotFoundError(f"ranges file not found: {self.path}")
        # spot -> action label -> {combo: weight}
        self.ranges: dict[str, dict[str, dict[str, float]]] = {}
        self._parse()

    def _parse(self) -> None:
        spot = None
        action = None
        buf: list[str] = []

        def flush():
            nonlocal buf
            if spot is not None and action is not None and buf:
                text = " ".join(buf)
                table = self.ranges.setdefault(spot, {}).setdefault(action, {})
                for tok in text.split(","):
                    tok = tok.strip()
                    if not tok or ":" not in tok:
                        continue
                    combo, _, w = tok.partition(":")
                    combo = combo.strip()
                    try:
                        table[combo] = float(w.strip())
                    except ValueError:
                        continue
            buf = []

        for raw in self.path.read_text().splitlines():
            line = raw.strip()
            if line.startswith("#"):
                continue
            m_spot = re.match(r"^===\s*(\S+)\s*===$", line)
            if m_spot:
                flush()
                spot = m_spot.group(1)
                action = None
                continue
            m_act = re.match(r"^(ALL|RAISE|CALL|FOLD):\s*(.*)$", line)
            if m_act:
                flush()
                action = m_act.group(1)
                rest = m_act.group(2).strip()
                buf = [rest] if rest else []
                continue
            if line:  # continuation of the current action's range
                buf.append(line)
        flush()

    # -- queries ------------------------------------------------------------

    def covered_spots(self) -> list[str]:
        return [s for s in _SPOTS if s in self.ranges]

    def lookup(self, hand: str, position: str, facing: str) -> PreflopResult:
        """Look up the GTO strategy for `hand` at the spot implied by
        (`position`, `facing`).

        `hand` may be shorthand or English (see `parse_hand`).
        """
        try:
            key = parse_hand(hand)
        except ValueError as exc:
            return PreflopResult(spot="?", hand=hand, covered=False,
                                 in_range=False, note=f"unparseable hand: {exc}")

        spot = classify_spot(position, facing)
        if spot is None:
            return PreflopResult(spot="UNCOVERED", hand=key, covered=False,
                                 in_range=False,
                                 note="preflop node not in the range chart; "
                                      "use your own judgement")
        return self.lookup_spot(key, spot)

    def lookup_spot(self, combo_or_hand: str, spot: str) -> PreflopResult:
        """Look up a combo (canonical key or any parseable hand) at an
        explicit spot key."""
        try:
            key = combo_or_hand if (len(combo_or_hand) == 4 and combo_or_hand in
                                    self._all_combos(spot)) else parse_hand(combo_or_hand)
        except ValueError as exc:
            return PreflopResult(spot=spot, hand=combo_or_hand, covered=spot in self.ranges,
                                 in_range=False, note=f"unparseable hand: {exc}")

        if spot not in self.ranges:
            return PreflopResult(spot=spot, hand=key, covered=False, in_range=False,
                                 note=f"spot {spot} not present in ranges file")

        spot_tbl = self.ranges[spot]
        freqs: dict[str, float] = {}
        for label, cls in (("RAISE", "raise"), ("CALL", "call"), ("FOLD", "fold")):
            tbl = spot_tbl.get(label)
            if tbl and key in tbl:
                freqs[cls] = tbl[key]

        if not freqs:
            # Combo not listed under any action => weight 0 everywhere. For a
            # terminal spot that means it's a pure fold (never reaches here);
            # for a continue spot it means fold/never-defend.
            return PreflopResult(spot=spot, hand=key, covered=True, in_range=False,
                                 action="fold", frequencies={"fold": 1.0},
                                 note="combo not in any action range (weight 0); "
                                      "default fold")

        total = sum(freqs.values())
        if total > 0:
            freqs = {k: v / total for k, v in freqs.items()}
        best = max(freqs, key=freqs.get)

        action = best
        amount = None
        if best == "raise":
            amount = _RAISE_SIZE_CHIPS.get(spot)
        elif best == "call" and spot in _CALL_IS_CHECK:
            action = "check"

        return PreflopResult(spot=spot, hand=key, covered=True, in_range=True,
                             frequencies=freqs, action=action, amount_chips=amount)

    def _all_combos(self, spot: str) -> set[str]:
        out: set[str] = set()
        for tbl in self.ranges.get(spot, {}).values():
            out.update(tbl.keys())
        return out


# Module-level singleton for convenience.
_default: PreflopGto | None = None


def get_default() -> PreflopGto:
    global _default
    if _default is None:
        _default = PreflopGto()
    return _default
