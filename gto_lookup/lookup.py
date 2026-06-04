"""GtoLookup — map a live HU 200BB node onto the solve database.

Public surface:
  GtoLookup(root).query(matchup, board, action_history, hero_hole) -> SpotResult
  GtoLookup(root).query_preflop(hero_hole, hero_pos)               -> SpotResult

`query` walks the solve tree: it canonicalizes the board, opens the matching
flop file, then replays the postflop action history token-by-token (snapping
live bet sizes to the tree, texture-substituting unsampled turn/river cards)
to land on the hero's decision node. The result carries the range strategy,
the hero's exact per-combo strategy, range stats, and a confidence tier.
"""

from __future__ import annotations

import functools
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import zstandard

_HISTORY_RE = re.compile(rb'"history":(\[[^\]]*\])')
_BOARD_RE = re.compile(rb'"board":(\[[^\]]*\])')

from gto_lookup import actions as A
from gto_lookup import combo as C
from gto_lookup import texture as T
from gto_lookup.index import load_index
from gto_lookup.iso import canonicalize

# confidence tiers
EXACT, APPROX, LOW, MISS = "EXACT", "APPROX", "LOW", "MISS"
_CONF_RANK = {EXACT: 3, APPROX: 2, LOW: 1, MISS: 0}

# a snapped bet that misses the tree by more than this fraction of pot
# downgrades confidence to LOW.
_SNAP_LOW_FRAC = 0.20


def _action_type(token: str) -> str:
    if token in ("check", "call", "fold"):
        return token
    if token.startswith("bet_"):
        return "bet"
    if token.startswith("raise_to_"):
        return "raise"
    if token.startswith("allin_"):
        return "allin"
    return "unknown"


@dataclass
class ActionFreq:
    action: str               # solver token, e.g. 'bet_165'
    action_type: str          # check|call|fold|bet|raise|allin
    amount_chips: int | None
    frequency: float

    def as_dict(self) -> dict:
        d = {"action": self.action, "type": self.action_type, "freq": round(self.frequency, 4)}
        if self.amount_chips is not None:
            d["amount_chips"] = self.amount_chips
        return d


@dataclass
class SpotResult:
    confidence: str
    matchup: str = ""
    street: str = ""
    board: list[str] = field(default_factory=list)
    to_act: str = ""
    pot: int = 0
    spr: float = 0.0
    actions: list[ActionFreq] = field(default_factory=list)        # range strategy
    hero_actions: list[ActionFreq] | None = None                   # per-combo strategy
    hero_equity: float | None = None
    hero_ev: float | None = None
    range_advantage: str = ""
    nut_advantage: str = ""
    oop_stats: dict = field(default_factory=dict)
    ip_stats: dict = field(default_factory=dict)
    match_quality: float = 1.0
    notes: list[str] = field(default_factory=list)

    def best_action(self) -> ActionFreq | None:
        pool = self.hero_actions or self.actions
        return max(pool, key=lambda a: a.frequency) if pool else None

    def to_tool_json(self) -> dict:
        """Compact dict handed to the LLM as the tool result."""
        out: dict = {
            "confidence": self.confidence,
            "matchup": self.matchup,
            "street": self.street,
            "board": self.board,
            "to_act": self.to_act,
            "pot_chips": self.pot,
            "spr": round(self.spr, 2),
            "range_strategy": [a.as_dict() for a in self.actions],
            "range_advantage": self.range_advantage,
            "nut_advantage": self.nut_advantage,
        }
        if self.hero_actions is not None:
            out["hero_gto_strategy"] = [a.as_dict() for a in self.hero_actions]
            out["hero_equity"] = round(self.hero_equity, 4) if self.hero_equity is not None else None
            out["hero_ev_chips"] = round(self.hero_ev, 1) if self.hero_ev is not None else None
        if self.oop_stats:
            out["oop_stats"] = self.oop_stats
        if self.ip_stats:
            out["ip_stats"] = self.ip_stats
        if self.match_quality < 1.0:
            out["match_quality"] = round(self.match_quality, 3)
        if self.notes:
            out["notes"] = self.notes
        return out


@dataclass
class _ParsedFile:
    """Lazily-parsed solve file.

    Full `json.loads` of all ~28 k spot lines costs ~8 s; instead we
    regex-scan each line's `history`/`board` (~1 s) and `json.loads` only
    the handful of spots actually visited on a walk.
    """
    header: dict
    byte_lines: list[bytes]                 # raw decoded lines (line 0 = header)
    line_of_history: dict[tuple, int]       # tuple(history) -> byte_lines index
    sampled_turns: list[str]                # distinct 4th board cards
    sampled_rivers: dict[str, list[str]]    # turn card -> distinct 5th cards
    _spot_cache: dict[int, dict] = field(default_factory=dict)

    def spot(self, history: tuple) -> dict | None:
        """Return the (lazily parsed) spot record for an exact history."""
        idx = self.line_of_history.get(history)
        if idx is None:
            return None
        cached = self._spot_cache.get(idx)
        if cached is None:
            cached = json.loads(self.byte_lines[idx])
            self._spot_cache[idx] = cached
        return cached


class GtoLookup:
    def __init__(self, root: str | None = None, *, cache_files: int = 48):
        # Pre-solved combo database (~115 GB of solver outputs) is not shipped with
        # the repo. Point SOLVES_COMBO_ROOT at a local copy, or pass `root=` directly.
        root = root or os.environ.get("SOLVES_COMBO_ROOT", "solves_combo")
        self.root = Path(root)
        self.index = load_index(self.root)
        # bind the LRU cache per instance so it's GC'd with the object
        self._load_file = functools.lru_cache(maxsize=cache_files)(self._load_file_uncached)

    # ── file loading ─────────────────────────────────────────────────────────

    def _load_file_uncached(self, path: str) -> _ParsedFile:
        dctx = zstandard.ZstdDecompressor()
        with open(path, "rb") as fh:
            raw = dctx.stream_reader(fh).read()
        byte_lines = raw.split(b"\n")
        header = json.loads(byte_lines[0])

        line_of_history: dict[tuple, int] = {}
        sampled_turns: set[str] = set()
        sampled_rivers: dict[str, set[str]] = {}
        for i, bln in enumerate(byte_lines[1:], start=1):
            if not bln:
                continue
            hm = _HISTORY_RE.search(bln)
            bm = _BOARD_RE.search(bln)
            if hm is None or bm is None:
                continue
            history = tuple(json.loads(hm.group(1)))
            board = json.loads(bm.group(1))
            line_of_history[history] = i
            if len(board) >= 4:
                sampled_turns.add(board[3])
            if len(board) >= 5:
                sampled_rivers.setdefault(board[3], set()).add(board[4])
        return _ParsedFile(
            header=header,
            byte_lines=byte_lines,
            line_of_history=line_of_history,
            sampled_turns=sorted(sampled_turns),
            sampled_rivers={k: sorted(v) for k, v in sampled_rivers.items()},
        )

    # ── postflop query ───────────────────────────────────────────────────────

    def query(self, matchup: str, board: list[str], action_history: list[str],
              hero_hole: list[str]) -> SpotResult:
        """Look up the GTO strategy for the current node.

        `board` is 0/3/4/5 cards; `action_history` is the GTOW flat history
        (with `_` separators); `hero_hole` is the hero's two cards.
        """
        if len(board) < 3:
            return self.query_preflop(hero_hole, matchup_hint=matchup)

        canon = canonicalize(board, hero_hole)
        board_key = canon["board_key"]
        path = self.index.get((matchup, board_key))
        if path is None:
            return SpotResult(confidence=MISS, matchup=matchup,
                              notes=[f"flop {board_key} not in {matchup} solve set"])

        pf = self._load_file(path)
        flop = canon["flop"]
        rest = canon["board_rest"]              # canonical turn/river
        full_board = flop + rest

        streets = A.split_streets(action_history)
        postflop = streets[1:]                  # flop, turn, river action lists

        history: list[str] = []
        notes: list[str] = []
        conf = EXACT
        quality = 1.0
        chosen_turn: str | None = None

        def downgrade(level: str) -> None:
            nonlocal conf
            if _CONF_RANK[level] < _CONF_RANK[conf]:
                conf = level

        for street_idx, street_actions in enumerate(postflop):
            # a chance card precedes every street after the flop
            if street_idx >= 1:
                live_card = full_board[2 + street_idx] if len(full_board) > 2 + street_idx else None
                if live_card is None:
                    break
                if street_idx == 1:
                    sampled = pf.sampled_turns
                    ref_board = flop
                else:
                    sampled = pf.sampled_rivers.get(chosen_turn or "", [])
                    ref_board = flop + ([chosen_turn] if chosen_turn else [])
                # a substituted card must not collide with hero's hole cards
                sampled = [c for c in sampled if c not in canon["hole"]]
                if not sampled:
                    notes.append(f"no sampled cards for street {street_idx}")
                    downgrade(LOW)
                    break
                chosen, q = T.nearest_card(ref_board, live_card, sampled)
                if chosen != live_card:
                    downgrade(APPROX)
                    quality = min(quality, q)
                    notes.append(f"street{street_idx} {live_card}->{chosen} q={q:.2f}")
                if street_idx == 1:
                    chosen_turn = chosen
                history.append(f"deal_{chosen}")

            for live_tok in street_actions:
                spot = pf.spot(tuple(history))
                if spot is None:
                    notes.append(f"history diverged at {history}")
                    downgrade(MISS)
                    return self._spot_result(matchup, conf, None, pf, full_board,
                                             canon, quality, notes)
                menu = spot["actions"]
                try:
                    snapped, err = A.snap_live_action(live_tok, menu)
                except (KeyError, ValueError) as exc:
                    notes.append(f"unmatched action {live_tok!r}: {exc}")
                    downgrade(LOW)
                    return self._spot_result(matchup, conf, spot, pf, full_board,
                                             canon, quality, notes)
                if err > 0 and spot.get("pot"):
                    if err / spot["pot"] > _SNAP_LOW_FRAC:
                        downgrade(LOW)
                        notes.append(f"snap {live_tok}->{snapped} off by {err:.0f} chips")
                history.append(snapped)

        final_spot = pf.spot(tuple(history))
        if final_spot is None:
            notes.append(f"no spot at final history {history}")
            downgrade(MISS)
        return self._spot_result(matchup, conf, final_spot, pf, full_board,
                                 canon, quality, notes)

    def _spot_result(self, matchup, conf, spot, pf, full_board, canon,
                      quality, notes) -> SpotResult:
        if spot is None:
            return SpotResult(confidence=MISS, matchup=matchup, board=full_board,
                              match_quality=quality, notes=notes)

        actions_menu = spot["actions"]
        range_strat = spot["range_strategy"]
        acts = [
            ActionFreq(action=tok, action_type=_action_type(tok),
                       amount_chips=A.solver_token_amount(tok),
                       frequency=range_strat[i])
            for i, tok in enumerate(actions_menu)
        ]

        hero_acts = None
        hero_eq = hero_ev = None
        combo = C.hero_combo_strategy(spot, pf.header, canon["hole"])
        if combo is not None:
            hero_acts = [
                ActionFreq(action=tok, action_type=_action_type(tok),
                           amount_chips=A.solver_token_amount(tok),
                           frequency=combo["strategy"][i])
                for i, tok in enumerate(actions_menu)
            ]
            hero_eq, hero_ev = combo["equity"], combo["ev"]
        else:
            notes = notes + ["hero hand not in solved range; range strategy only"]
            if _CONF_RANK[conf] > _CONF_RANK[LOW]:
                conf = LOW

        street = {3: "flop", 4: "turn", 5: "river"}.get(len(spot["board"]), "?")
        # drop the bulky per-bucket histogram; keep the scalar composition
        def _trim(stats: dict) -> dict:
            return {k: round(v, 4) for k, v in stats.items()
                    if k != "hist" and isinstance(v, (int, float))}
        return SpotResult(
            confidence=conf, matchup=matchup, street=street, board=spot["board"],
            to_act=spot["to_act"], pot=spot["pot"], spr=spot.get("spr", 0.0),
            actions=acts, hero_actions=hero_acts, hero_equity=hero_eq, hero_ev=hero_ev,
            range_advantage=spot.get("range_advantage", ""),
            nut_advantage=spot.get("nut_advantage", ""),
            oop_stats=_trim(spot.get("oop", {})), ip_stats=_trim(spot.get("ip", {})),
            match_quality=quality, notes=notes,
        )

    # ── preflop query ────────────────────────────────────────────────────────

    def query_preflop(self, hero_hole: list[str], *, matchup_hint: str = "",
                       hero_pos: str = "") -> SpotResult:
        """Report the hero hand's membership in each matchup's seed range.

        The solves don't have explicit preflop decision nodes; the preflop
        range is frozen as the seed of each postflop solve. Membership across
        SRP/3BP/4BP tells the LLM how the hand is played preflop.
        """
        from gto_lookup.combo import hand_key

        notes: list[str] = []
        membership: dict[str, dict] = {}
        for mu in ("SRP", "3BP", "4BP"):
            # any flop file's header carries the full preflop seed range
            sample_path = next((p for (m, _b), p in self.index.items() if m == mu), None)
            if sample_path is None:
                continue
            pf = self._load_file(sample_path)
            key = hand_key(hero_hole)
            membership[mu] = {
                "in_oop_range": key in pf.header["combos_oop"],
                "in_ip_range": key in pf.header["combos_ip"],
            }
        notes.append("preflop: seed-range membership only (no preflop decision nodes)")
        res = SpotResult(confidence=APPROX, matchup=matchup_hint or "preflop",
                         street="preflop", notes=notes)
        # stuff membership into oop_stats so to_tool_json surfaces it
        res.oop_stats = {"preflop_range_membership": membership}
        return res
