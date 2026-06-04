import random
from typing import Protocol

from models import ActRequest, GameServiceResponse, GameState


class PokerAgent(Protocol):
    async def act(self, game_state: GameServiceResponse) -> ActRequest: ...


class CheckCallAgent:
    async def act(self, game_state: GameServiceResponse) -> ActRequest:
        legal_actions = game_state.game_state.legal_actions
        action = "k" if "k" in legal_actions else "c"
        return ActRequest(action=action)


class AllinAgent:
    async def act(self, game_state: GameServiceResponse) -> ActRequest:
        legal_actions = game_state.game_state.legal_actions
        if "b" in legal_actions:
            action = "b"
            amount = game_state.game_state.raise_range.max
        else:
            action = "c"
            amount = None
        return ActRequest(action=action, amount=amount)


class RandomUniformAgent:
    async def act(self, game_state: GameServiceResponse) -> ActRequest:
        legal_actions = game_state.game_state.legal_actions
        sampled_action = random.choice(legal_actions)
        amount = None
        if sampled_action == "b":
            amount = int(random.uniform(game_state.game_state.raise_range.min, game_state.game_state.raise_range.max))
        return ActRequest(action=sampled_action, amount=amount)


class AlwaysFoldAgent:
    async def act(self, game_state: GameServiceResponse) -> ActRequest:
        legal_actions = game_state.game_state.legal_actions
        if "f" in legal_actions:
            action = "f"
        else:
            action = "k"
        return ActRequest(action=action)


# HUNL 200BB game constants (50/100 blinds, 20000 stacks) — see collect_data.py.
_BB = 100.0
_SB = 50.0


class DataCollectionAgent:
    """Mixed-strategy agent that maximizes game-tree coverage for training data.

    Action mix (unchanged): facing no bet → check 40%, bet 60%; facing a bet →
    fold 10%, raise 45%, call 45%.

    Bet *sizing* is GTO-plausible, not manic: preflop raises are small multiples
    of the facing bet, hard-capped well below the stack (never an open-jam);
    postflop bets are pot fractions, with an all-in only in genuinely low-SPR
    spots. This keeps GTO Wizard responding to in-distribution situations while
    still sampling a spread of sizes for coverage. (The old policy shoved all-in
    on ~1/8 of every bet — producing 200bb preflop open-jams and overbet-jams
    into tiny pots, off-tree spots GTOW never faces in real play.)
    """

    # Postflop pot-fraction sizes and their sampling weights (bias toward small).
    _POSTFLOP_FRACTIONS: list[float] = [0.33, 0.5, 0.67, 1.0, 1.5]
    _POSTFLOP_WEIGHTS: list[int] = [22, 28, 22, 18, 10]

    def __init__(self, seed: int | None = None, allow_allin: bool = True,
                 max_preflop_bb: float = 25.0) -> None:
        # Local RNG so seeded collection runs are reproducible; unseeded otherwise.
        self._rng = random.Random(seed)
        self._allow_allin = allow_allin
        self._max_preflop_bb = max_preflop_bb

    async def act(self, game_state: GameServiceResponse) -> ActRequest:
        gs = game_state.game_state
        legal = set(gs.legal_actions)

        if "k" in legal:
            if "b" not in legal or self._rng.random() < 0.40:
                return ActRequest(action="k")
            return self._make_bet(gs)

        r = self._rng.random()
        if "f" in legal and r < 0.10:
            return ActRequest(action="f")
        if "b" in legal and r >= 0.55:
            return self._make_bet(gs)
        return ActRequest(action="c")

    @staticmethod
    def _current_bet(action_history: list[str]) -> float:
        """Highest cumulative bet on the current street, falling back to the big
        blind so a preflop open is sized off the BB. Mirrors
        spot_state._current_bet_on_street / prepare_training_data."""
        seg: list[str] = []
        for tok in action_history:
            if tok == "_":
                seg = []
            else:
                seg.append(tok)
        cur = _BB
        for tok in seg:
            if tok.startswith("b"):
                try:
                    cur = max(cur, float(tok[1:]))
                except ValueError:
                    continue
        return cur

    def _make_bet(self, gs: GameState) -> ActRequest:
        assert gs.raise_range is not None, "raise_range must be set when 'b' is a legal action"
        lo, hi = int(gs.raise_range.min), int(gs.raise_range.max)
        # Only a jam is legal (low SPR / short stack) — no other sizing possible.
        if hi - lo <= int(_BB):
            return ActRequest(action="b", amount=hi)
        if gs.street == "preflop":
            amount = self._preflop_amount(gs, lo, hi)
        else:
            amount = self._postflop_amount(gs, lo, hi)
        return ActRequest(action="b", amount=max(lo, min(hi, amount)))

    def _preflop_amount(self, gs: GameState, lo: int, hi: int) -> int:
        if self._rng.random() < 0.10:
            return lo  # min-raise, lower-tail coverage
        facing = self._current_bet(gs.action_history)
        if facing <= _BB:
            # Open raise: 2.0–3.0bb (raise-TO), weighted toward 2.0–2.5bb.
            mult_bb = self._rng.choices([2.0, 2.2, 2.5, 3.0], weights=[25, 30, 30, 15])[0]
            raw = int(mult_bb * _BB)
        else:
            # 3bet / 4bet+: a small multiple of the current raise-to.
            mult = self._rng.choices([2.2, 2.7, 3.0, 3.5], weights=[20, 30, 30, 20])[0]
            raw = int(facing * mult)
        # Hard cap so deep-stacked preflop raises never approach an open-jam.
        return min(raw, int(self._max_preflop_bb * _BB))

    def _postflop_amount(self, gs: GameState, lo: int, hi: int) -> int:
        if self._rng.random() < 0.10:
            return lo  # min-raise
        pot = gs.total_pot
        # Sensible shove only at low SPR (effective stack ≲ pot); never a 200bb
        # jam into a tiny pot.
        if self._allow_allin and hi <= int(pot * 2.0) and self._rng.random() < 0.10:
            return hi
        frac = self._rng.choices(self._POSTFLOP_FRACTIONS, weights=self._POSTFLOP_WEIGHTS)[0]
        return int(pot * frac)
