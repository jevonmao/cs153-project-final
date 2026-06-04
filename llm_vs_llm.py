"""
Two LLM agents playing No-Limit Heads-Up Hold'em via rlcard.

Each agent receives a natural-language description of the game state and
legal actions, calls an LLM (Claude by default), and maps the response
back to an rlcard action ID.

Usage:
    python llm_vs_llm.py
    python llm_vs_llm.py --num-hands 20 --model0 claude-sonnet-4-6 --model1 claude-haiku-4-5-20251001
"""

import argparse
import concurrent.futures
import datetime
import itertools
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field

# Line-buffer stdout so progress is visible mid-run even when output is piped
# to a file (Python block-buffers a non-TTY stdout by default).
try:
    sys.stdout.reconfigure(line_buffering=True)
except (AttributeError, ValueError):
    pass

import rlcard
from rlcard.utils import set_seed
from treys import Card, Evaluator
from tqdm import tqdm
# Backend SDKs (anthropic / openai / torch+transformers) are imported lazily
# inside their agent classes so a run only needs the SDK it actually uses.

# rlcard default game constants (game.small_blind=1, game.big_blind=2, init_chips=100)
BB           = 2    # big blind in chips
SB           = 1    # small blind in chips
INITIAL_POT  = SB + BB   # pot at hole-card deal (blinds posted before cards)

# rlcard no-limit-holdem action IDs (rlcard.games.nolimitholdem.game.Action)
ACTION_FOLD       = 0
ACTION_CHECK_CALL = 1
ACTION_RAISE_HALF = 2
ACTION_RAISE_POT  = 3
ACTION_ALLIN      = 4

ACTION_NAMES = {
    ACTION_FOLD:       "fold",
    ACTION_CHECK_CALL: "check_call",
    ACTION_RAISE_HALF: "raise_half_pot",
    ACTION_RAISE_POT:  "raise_pot",
    ACTION_ALLIN:      "all_in",
}

SYSTEM_PROMPT = """\
You are an expert no-limit Texas Hold'em poker player.
You will be shown the current game state and legal actions.
Respond with ONLY the action name — one of: fold, check_call, raise_half_pot, raise_pot, all_in.
Do not include any explanation."""

# ---------------------------------------------------------------------------
# Equity estimation (treys Monte Carlo)
# ---------------------------------------------------------------------------

_EVALUATOR  = Evaluator()
_ALL_CARDS  = [Card.new(r + s) for r in "23456789TJQKA" for s in "shdc"]

_SUIT_MAP = {"S": "s", "H": "h", "D": "d", "C": "c"}


def _to_treys(card: str) -> int:
    """Convert rlcard card string ('HK') to treys integer."""
    return Card.new(card[1] + _SUIT_MAP[card[0]])


def _equity(hero_cards: list[str], board_cards: list[str], n_samples: int = 300) -> float:
    """
    Monte Carlo equity for hero vs one random opponent.
    hero_cards/board_cards use rlcard format ('HK', 'SA', …).
    Returns fraction of samples hero wins or ties.
    """
    hero  = [_to_treys(c) for c in hero_cards]
    board = [_to_treys(c) for c in board_cards]
    used  = set(hero + board)
    avail = [c for c in _ALL_CARDS if c not in used]

    n_board_needed = 5 - len(board)
    wins = 0.0
    for _ in range(n_samples):
        draw    = random.sample(avail, 2 + n_board_needed)
        villain = draw[:2]
        run_out = board + draw[2:]
        h = _EVALUATOR.evaluate(run_out, hero)
        v = _EVALUATOR.evaluate(run_out, villain)
        if h < v:           # lower score = better hand in treys
            wins += 1.0
        elif h == v:
            wins += 0.5
    return wins / n_samples


def _equity_vs_known(hero_cards: list[str], villain_cards: list[str],
                     board_cards: list[str], n_samples: int = 4000) -> float:
    """
    Equity of hero vs a *known* villain hand given a partial board.
    Exact enumeration when ≤2 board cards remain; Monte Carlo otherwise.
    Returns hero's share of the pot (win = 1, tie = 0.5).
    """
    hero    = [_to_treys(c) for c in hero_cards]
    villain = [_to_treys(c) for c in villain_cards]
    board   = [_to_treys(c) for c in board_cards]
    avail   = [c for c in _ALL_CARDS if c not in set(hero + villain + board)]
    need    = 5 - len(board)

    if need == 0:
        runouts = [()]
    elif need <= 2:                       # exact enumeration
        runouts = itertools.combinations(avail, need)
    else:                                 # Monte Carlo
        runouts = (tuple(random.sample(avail, need)) for _ in range(n_samples))

    wins = total = 0.0
    for extra in runouts:
        run = board + list(extra)
        h = _EVALUATOR.evaluate(run, hero)
        v = _EVALUATOR.evaluate(run, villain)
        wins  += 1.0 if h < v else (0.5 if h == v else 0.0)
        total += 1.0
    return wins / total


def _settle_allin(trajectories: list, event_log: list) -> list | None:
    """
    If a hand ended with both players all-in (cards still to come), return the
    exact-equity expected payoffs instead of the random board runout — this
    removes the runout variance. Returns [p0, p1] net chips, or None if the
    hand was not an all-in showdown.
    """
    states0 = [s for s in trajectories[0] if isinstance(s, dict)]
    if not states0 or not event_log:
        return None
    term   = states0[-1]["raw_obs"]
    chips  = [int(c) for c in term["all_chips"]]
    stakes = term.get("stakes", [0, 0])
    full   = chips[0] + int(stakes[0])    # starting stack

    # All-in iff both players committed their entire (equal) stack.
    if not (chips[0] == chips[1] == full) or full == 0:
        return None

    hero    = trajectories[0][0]["raw_obs"]["hand"]
    villain = trajectories[1][0]["raw_obs"]["hand"]
    final_board = term["public_cards"]

    # Board known when the all-in completed = prefix for the last action's street.
    n_board = {"Stage.PREFLOP": 0, "Stage.FLOP": 3,
               "Stage.TURN": 4, "Stage.RIVER": 5}.get(event_log[-1]["street"], 0)
    board = final_board[:n_board]

    eq0   = _equity_vs_known(hero, villain, board)
    pot   = chips[0] + chips[1]
    net0  = pot * eq0 - chips[0]          # expected winnings, net of own stake
    return [net0, -net0]


# ---------------------------------------------------------------------------
# EV adjustment — luck-adjusted winrate (per-street equity control variate)
# ---------------------------------------------------------------------------
# NOTE: This is *not* AIVAT.  True AIVAT (Burch, Schmid, Moravčík & Bowling,
# AAAI 2018) requires (a) a fitted value function over public states and
# (b) the action-correction term, which needs the players' action
# probabilities.  We have neither.
#
# What this is instead: the standard poker "EV adjustment" / luck-adjusted
# winrate, generalised to every street.  At each chance node c (card deal):
#
#   adjustment_c = (equity_after_deal - equity_before_deal) * pot_at_deal
#
# where equity is hand equity vs a uniform-random opponent.  Because equity
# vs a fixed opponent model is a martingale in the dealt card, each term has
# zero expectation, so  ev_adjusted = actual_chips_won - sum(adjustments)  is
# an unbiased estimator of the player's result with the card-luck removed.
# It is a *valid* variance-reduction control variate, just a weaker one than
# AIVAT (the value function is crude and there is no action correction).

def _ev_adjustment(trajectories: list, player_id: int) -> float:
    """
    Compute the EV (luck) adjustment in chips for player_id.

    rlcard always appends a synthetic terminal state (Stage.RIVER, full 5-card
    board) after the hand ends, even for hands that ended by fold earlier.
    We must not treat those phantom community cards as real chance nodes.

    Real chance nodes:
      - Hole card deal: always.
      - Flop/Turn/River: real if (a) that stage appears in a decision state
        (a player actually acted on that street), OR (b) both players are
        fully committed (all-in call resolved to showdown).

    Pot timing:
      - Pot at flop deal  = last known pot in Stage.PREFLOP (after preflop ends)
      - Pot at turn deal  = last known pot in Stage.FLOP    (after flop betting)
      - Pot at river deal = last known pot in Stage.TURN    (after turn betting)
    """
    all_states = [s for s in trajectories[player_id] if isinstance(s, dict)]
    if len(all_states) < 2:
        return 0.0

    decision_states = all_states[:-1]   # actual decision points (excludes terminal)
    terminal_obs    = all_states[-1]["raw_obs"]

    hero_cards  = decision_states[0]["raw_obs"]["hand"]
    final_board = terminal_obs["public_cards"]   # may contain phantom cards

    # Last pot seen at each stage across all states (including terminal).
    # stage_last_pot[S] = pot AFTER all betting on stage S ends (used as
    # pot-at-deal-time for the NEXT street's community card correction).
    stage_last_pot: dict[str, float] = {}
    for s in all_states:
        obs = s["raw_obs"]
        stage_last_pot[str(obs["stage"])] = float(obs["pot"])

    terminal_pot = float(terminal_obs["pot"])

    # Stages that had real player decisions (not phantom).
    decision_stages = {str(s["raw_obs"]["stage"]) for s in decision_states}

    # Detect preflop all-in call: both players fully committed, but no
    # postflop decision states exist.  Terminal all_chips should be equal.
    terminal_chips = terminal_obs.get("all_chips", [0, 0])
    c0, c1 = float(terminal_chips[0]), float(terminal_chips[1])
    preflop_allin_call = (
        len(final_board) >= 3
        and not (decision_stages & {"Stage.FLOP", "Stage.TURN", "Stage.RIVER"})
        and abs(c0 - c1) <= 2   # both put in equal amounts → call, not fold
    )

    def _street_real(stage_key: str) -> bool:
        return stage_key in decision_stages or preflop_allin_call

    adjustment  = 0.0
    prev_equity = 0.5   # before hole cards

    # 1. Hole card term (always applies; pot = blinds = INITIAL_POT)
    eq = _equity(hero_cards, [])
    adjustment  += (eq - prev_equity) * INITIAL_POT
    prev_equity  = eq

    # 2. Flop — pot at deal = last pot seen during preflop
    if len(final_board) >= 3 and _street_real("Stage.FLOP"):
        pot = stage_last_pot.get("Stage.PREFLOP", terminal_pot)
        eq  = _equity(hero_cards, final_board[:3])
        adjustment  += (eq - prev_equity) * pot
        prev_equity  = eq

    # 3. Turn — pot at deal = last pot seen during flop
    if len(final_board) >= 4 and _street_real("Stage.TURN"):
        pot = stage_last_pot.get("Stage.FLOP", terminal_pot)
        eq  = _equity(hero_cards, final_board[:4])
        adjustment  += (eq - prev_equity) * pot
        prev_equity  = eq

    # 4. River — pot at deal = last pot seen during turn
    if len(final_board) >= 5 and _street_real("Stage.RIVER"):
        pot = stage_last_pot.get("Stage.TURN",
              stage_last_pot.get("Stage.FLOP", terminal_pot))
        eq  = _equity(hero_cards, final_board[:5])
        adjustment  += (eq - prev_equity) * pot

    return adjustment


# ---------------------------------------------------------------------------
# Per-hand result and session statistics
# ---------------------------------------------------------------------------

@dataclass
class HandResult:
    chips: float                 # raw chip payoff from rlcard
    ev_adjustment_chips: float   # luck (card-equity) component, chips

    @property
    def bb(self) -> float:
        return self.chips / BB

    @property
    def ev_adjusted_chips(self) -> float:
        return self.chips - self.ev_adjustment_chips

    @property
    def ev_adjusted_bb(self) -> float:
        return self.ev_adjusted_chips / BB


class SessionStats:
    def __init__(self):
        self._results: list[list[HandResult]] = [[], []]

    def record(self, payoffs, ev_adjustments: list[float]) -> None:
        for pid in range(2):
            self._results[pid].append(
                HandResult(float(payoffs[pid]), ev_adjustments[pid])
            )

    def summary(self, player_id: int) -> dict:
        res = self._results[player_id]
        n   = len(res)
        if n == 0:
            return {}

        bbs        = [r.bb              for r in res]
        ev_adj_bbs = [r.ev_adjusted_bb  for r in res]

        mean_bb     = statistics.mean(bbs)
        std_bb      = statistics.stdev(bbs)        if n > 1 else 0.0
        mean_ev_adj = statistics.mean(ev_adj_bbs)
        std_ev_adj  = statistics.stdev(ev_adj_bbs) if n > 1 else 0.0

        se_bb     = std_bb     / math.sqrt(n)
        se_ev_adj = std_ev_adj / math.sqrt(n)

        return {
            "n":                     n,
            "bb_per_100":            mean_bb     * 100,
            "std_bb_per_100":        std_bb      * 100,
            "ci_95_lower":           (mean_bb     - 1.96 * se_bb)     * 100,
            "ci_95_upper":           (mean_bb     + 1.96 * se_bb)     * 100,
            "ev_adj_bb_per_100":     mean_ev_adj * 100,
            "ev_adj_std_bb_per_100": std_ev_adj  * 100,
            "ev_adj_ci_95_lower":    (mean_ev_adj - 1.96 * se_ev_adj) * 100,
            "ev_adj_ci_95_upper":    (mean_ev_adj + 1.96 * se_ev_adj) * 100,
        }

    def summary_lines(self, models: list[str], unit: str = "hand") -> list[str]:
        lines = ["=" * 64]
        for pid in range(2):
            s = self.summary(pid)
            if not s:
                continue
            lines.append(f"Player {pid}  ({models[pid]})")
            lines.append(f"  {unit.capitalize() + 's':<19}: {s['n']}")
            lines.append(f"  BB/100             : {s['bb_per_100']:+.1f}  ±{s['std_bb_per_100']:.1f}  "
                         f"95% CI [{s['ci_95_lower']:+.1f}, {s['ci_95_upper']:+.1f}]")
            lines.append(f"  EV-adj BB/100      : {s['ev_adj_bb_per_100']:+.1f}  ±{s['ev_adj_std_bb_per_100']:.1f}  "
                         f"95% CI [{s['ev_adj_ci_95_lower']:+.1f}, {s['ev_adj_ci_95_upper']:+.1f}]")
            lines.append("  (EV-adj = card-luck removed; not AIVAT — see _ev_adjustment docstring)")
            if unit == "deal":
                lines.append("  (duplicate mode: BB/100 is per-hand; CI uses the deal as the "
                             "independent unit — card luck cancels within a mirrored pair)")
            lines.append("")
        return lines


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Preflop GTO chart routing (optional, --p0-preflop-tool / --p1-preflop-tool)
# ---------------------------------------------------------------------------

_PREFLOP_GTO = None  # lazily loaded


def _rlcard_card_to_combo_part(c: str) -> str:
    """rlcard card like 'CA' (suit C, rank A) -> 'Ac' (rank then lowercase suit)."""
    if len(c) != 2:
        return ""
    s, r = c[0], c[1]
    return r + s.lower()


def _preflop_tool_action(state: dict) -> int | None:
    """If the current spot is one of the 5 covered preflop nodes, query the
    PreflopGto chart and translate the recommended action to an rlcard action
    ID. Returns None on uncovered spot / lookup error so the caller falls back
    to the LLM.
    """
    global _PREFLOP_GTO
    if _PREFLOP_GTO is None:
        from gto_lookup.preflop import PreflopGto  # local import to keep optional
        _PREFLOP_GTO = PreflopGto()

    raw = state.get("raw_obs", {})
    if raw.get("stage") not in ("PREFLOP", "preflop", 0):  # rlcard NLH stage enum
        return None

    hand = raw.get("hand", [])
    if len(hand) != 2:
        return None
    combo = _rlcard_card_to_combo_part(hand[0]) + _rlcard_card_to_combo_part(hand[1])

    # Position: in rlcard NLH HU, SB has 1 chip posted, BB has 2 at start.
    # mid-action `my_chips` reflects current commitment, but on the very first
    # action my_chips equals the blind. As soon as we act, my_chips grows. We
    # determine position from the lower-chip player at SB position.
    my_chips = raw.get("my_chips", 0)
    all_chips = raw.get("all_chips", [])
    if not all_chips or len(all_chips) != 2:
        return None
    # Identify hero's seat in all_chips
    seat = 0 if my_chips == all_chips[0] else 1
    other = 1 - seat
    # Number of preflop raises so far (rlcard's raise_nums[0] is PREFLOP)
    raise_nums = raw.get("raise_nums", [0])
    n_raises = raise_nums[0] if raise_nums else 0
    # Who is SB? At start, lowest chip count is SB. If both equal (= BB),
    # someone already called; the first player to act in HU NLH is SB,
    # so we look at whether hero has more chips committed than baseline 1.
    # Simpler: any time hero is acting and total chips on both sides are <=2,
    # we're at the blind stage. SB = whoever committed 1, BB = whoever committed 2.
    # Once raises happen, both go above 2 — but the RELATIVE ordering reverses
    # on each action.
    # Use the rlcard "button" / first-actor convention: SB acts first preflop.
    # We approximate by chip-history: if hero's chips < other's chips, hero is SB.
    if min(all_chips) == 1 and max(all_chips) == 2:
        hero_pos = "SB" if all_chips[seat] == 1 else "BB"
    else:
        hero_pos = "SB" if all_chips[seat] <= all_chips[other] else "BB"

    # Classify spot from (position, n_raises):
    #   SB + 0 raises             -> SB_FIRST_ACTION
    #   BB + 1 raise              -> BB_VS_SB_RAISE
    #   BB + 0 raises             -> BB_VS_SB_LIMP   (SB limped, BB to act)
    #   SB + 2 raises             -> SB_VS_BB_3BET
    #   BB + 3 raises             -> BB_VS_SB_4BET
    spot = None
    if hero_pos == "SB" and n_raises == 0:
        spot = "SB_FIRST_ACTION"
    elif hero_pos == "BB" and n_raises == 1:
        spot = "BB_VS_SB_RAISE"
    elif hero_pos == "BB" and n_raises == 0:
        spot = "BB_VS_SB_LIMP"
    elif hero_pos == "SB" and n_raises == 2:
        spot = "SB_VS_BB_3BET"
    elif hero_pos == "BB" and n_raises == 3:
        spot = "BB_VS_SB_4BET"
    if spot is None:
        return None  # uncovered spot — fall back to LLM

    try:
        res = _PREFLOP_GTO.lookup_spot(combo, spot)
    except Exception:
        return None
    if not res.covered or res.action is None:
        return None

    legal = list(state["legal_actions"].keys())
    if res.action == "fold":
        return ACTION_FOLD if ACTION_FOLD in legal else legal[0]
    if res.action in ("call", "check"):
        return ACTION_CHECK_CALL if ACTION_CHECK_CALL in legal else legal[0]
    if res.action == "raise":
        # Prefer raise_pot (closest to standard ~2-3x preflop opens / 3x 3bets)
        for a in (ACTION_RAISE_POT, ACTION_RAISE_HALF, ACTION_ALLIN):
            if a in legal:
                return a
        return legal[0]
    return None


class _BaseLLMAgent:
    """Shared agent logic: build a prompt, call the model, parse an action.

    prompt_format:
      'gtow'   — GTO Wizard NL narrative + <action></action> reply (the format
                 the local fine-tuned model was trained on; see _gtow_prompt).
      'simple' — terse key/value state dump (see _obs_to_text).
    """
    use_raw = False   # rlcard: agents return encoded action IDs

    preflop_tool = False  # if True, delegate preflop decisions to PreflopGto

    def __init__(self, player_id: int = 0, model: str = "", prompt_format: str = "gtow"):
        # player_id is a default seat only; decide() takes the seat per call so
        # one agent instance can play either seat (needed for duplicate hands).
        self.player_id = player_id
        self.model = model
        self.prompt_format = prompt_format
        self.stats = {"calls": 0, "parse_errors": 0}
        self._stats_lock = threading.Lock()  # stats touched by parallel hands

    def _generate(self, system: str, user: str) -> str:
        raise NotImplementedError

    def decide(self, state: dict, event_log: list, player_id: int | None = None) -> int:
        seat = self.player_id if player_id is None else player_id
        legal = list(state["legal_actions"].keys())

        # Preflop GTO chart short-circuits the LLM on covered nodes.
        if self.preflop_tool:
            tool_action = _preflop_tool_action(state)
            if tool_action is not None:
                with self._stats_lock:
                    self.stats["calls"] += 1
                    self.stats.setdefault("preflop_tool_hits", 0)
                    self.stats["preflop_tool_hits"] += 1
                return tool_action

        if self.prompt_format == "gtow":
            system = GTOW_SYSTEM_PROMPT
            user   = _gtow_prompt(state, seat, event_log)
        else:
            system = SYSTEM_PROMPT
            user   = _obs_to_text(state["raw_obs"], seat)

        text = self._generate(system, user)

        if self.prompt_format == "gtow":
            action_id, ok = _parse_gtow_action(text, state)
        else:
            action_id = _parse_action(text, legal)
            ok = ACTION_NAMES.get(action_id, "") in text.lower()
        with self._stats_lock:
            self.stats["calls"] += 1
            if not ok:
                self.stats["parse_errors"] += 1
        return action_id

    # rlcard compatibility — used if the env drives the agent (no event log)
    def step(self, state: dict) -> int:
        return self.decide(state, [])

    def eval_step(self, state: dict) -> tuple[int, dict]:
        return self.decide(state, []), {}


class LLMAgent(_BaseLLMAgent):
    """Anthropic (Claude)-backed agent."""

    def __init__(self, player_id, model, prompt_format="gtow", client=None):
        super().__init__(player_id, model, prompt_format)
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client

    def _generate(self, system: str, user: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=64,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text


# ---------------------------------------------------------------------------
# OpenAI / Azure AI Foundry client helpers
# ---------------------------------------------------------------------------

_ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


def _env(name: str) -> str | None:
    """Read a variable from the environment, falling back to the repo-root
    .env file. Environment variables take precedence."""
    if os.environ.get(name):
        return os.environ[name]
    if os.path.exists(_ENV_FILE):
        with open(_ENV_FILE) as f:
            for line in f:
                line = line.strip()
                if line.startswith(f"{name}="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    return val or None
    return None


_DO_DEFAULT_ENDPOINT = "https://inference.do-ai.run/v1"


def _make_openai_client(provider: str):
    """Build an OpenAI / Azure AI Foundry / DigitalOcean client from .env / env
    credentials. All three speak the OpenAI chat-completions wire format; only
    the base URL and the credential env var differ.

    Azure AI Foundry exposes an OpenAI-compatible endpoint at
    `https://<resource>.openai.azure.com/openai/v1/`; we point the standard
    OpenAI client at it via base_url (Microsoft's current recommendation —
    versionless, works for any deployed model).

    DigitalOcean's Gradient AI serverless inference exposes an OpenAI-compatible
    endpoint at `https://inference.do-ai.run/v1/`; the credential is a
    DigitalOcean model access key. Override the endpoint with
    DIGITALOCEAN_ENDPOINT if you use a dedicated/agent endpoint instead.
    """
    from openai import OpenAI
    if provider == "azure":
        endpoint = _env("AZURE_OPENAI_ENDPOINT")
        api_key  = _env("AZURE_OPENAI_API_KEY")
        missing = [n for n, v in (("AZURE_OPENAI_ENDPOINT", endpoint),
                                  ("AZURE_OPENAI_API_KEY", api_key)) if not v]
        if missing:
            raise RuntimeError("Azure provider needs in .env or env: "
                               + ", ".join(missing))
        base = endpoint.rstrip("/")
        if not base.endswith("/openai/v1"):
            base += "/openai/v1"
        return OpenAI(base_url=base + "/", api_key=api_key)

    if provider == "digitalocean":
        api_key = _env("DIGITALOCEAN_API_KEY") or _env("DO_INFERENCE_API_KEY")
        if not api_key:
            raise RuntimeError("DigitalOcean provider needs DIGITALOCEAN_API_KEY "
                               "(or DO_INFERENCE_API_KEY) in .env or env")
        base = (_env("DIGITALOCEAN_ENDPOINT") or _DO_DEFAULT_ENDPOINT).rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        return OpenAI(base_url=base + "/", api_key=api_key)

    key = _env("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set (checked environment and .env)")
    return OpenAI(api_key=key)


def _is_reasoning_model(model: str) -> bool:
    """o-series and GPT-5+ models are reasoning models (need
    max_completion_tokens + reasoning_effort, no temperature)."""
    m = model.lower()
    if m.startswith("o") and (len(m) < 2 or m[1].isdigit()):
        return True
    mt = re.match(r"gpt-(\d+)", m)
    return bool(mt) and int(mt.group(1)) >= 5


class OpenAIAgent(_BaseLLMAgent):
    """OpenAI / Azure AI Foundry / DigitalOcean-backed agent.

    provider='openai' uses the public OpenAI API; provider='azure' points the
    OpenAI client at an Azure AI Foundry v1 endpoint and `model` is the Azure
    deployment name (e.g. 'DeepSeek-V4-Pro'); provider='digitalocean' points it
    at DigitalOcean's Gradient AI inference endpoint and `model` is a
    DigitalOcean model id (e.g. 'llama3.3-70b-instruct').

    Reasoning models (GPT-5+, o-series) use max_completion_tokens +
    reasoning_effort; classic chat models (gpt-4.x, DeepSeek, …) use
    temperature + max_tokens.
    """

    def __init__(self, player_id, model, prompt_format="gtow", provider="openai",
                 client=None, reasoning_effort="minimal",
                 max_completion_tokens=2048, max_tokens=1024):
        super().__init__(player_id, model, prompt_format)
        self.provider = provider
        if client is None:
            client = _make_openai_client(provider)
        self.client = client
        self.is_reasoning = _is_reasoning_model(model)
        self.reasoning_effort = reasoning_effort
        self.max_completion_tokens = max_completion_tokens
        self.max_tokens = max_tokens

    def _generate(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system},
                    {"role": "user",   "content": user}]
        if self.is_reasoning:
            # GPT-5 / o-series: budget covers hidden reasoning; no temperature.
            kwargs = dict(model=self.model, messages=messages,
                          max_completion_tokens=self.max_completion_tokens)
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
        else:
            # Classic chat (gpt-4.x, DeepSeek, …). Generous max_tokens so a
            # model with a visible thinking phase isn't truncated before the
            # <action> tag; _parse_gtow_action extracts the tag from anywhere.
            kwargs = dict(model=self.model, messages=messages,
                          temperature=0, max_tokens=self.max_tokens)
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""


class HFLocalAgent(_BaseLLMAgent):
    """Local Hugging Face causal-LM agent. Loads a model from a path or Hub id
    and runs greedy generation. Uses GPU if available, else CPU."""

    def __init__(self, player_id, model_path, prompt_format="gtow", load_8bit=False):
        super().__init__(player_id, model_path, prompt_format)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if load_8bit:
            # 8-bit (bitsandbytes LLM.int8()) — halves VRAM (~8 GB for an 8B
            # model) so two models can share one 24 GB GPU.
            from transformers import BitsAndBytesConfig
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                device_map={"": 0} if self.device == "cuda" else None,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=torch.bfloat16
            ).to(self.device)
        self.model.eval()
        # One shared model — GPU generate() calls from parallel hands must
        # be serialised (PyTorch generate is not concurrency-safe).
        self._gpu_lock = threading.Lock()

    def _generate(self, system: str, user: str) -> str:
        import torch
        messages = [{"role": "system", "content": system},
                    {"role": "user",   "content": user}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True,
            return_tensors="pt", return_dict=True,
        )
        prompt_len = inputs["input_ids"].shape[1]
        with self._gpu_lock:
            inputs = inputs.to(self.device)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=24,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
        return self.tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)


class RuleAgent:
    """Non-LLM rule-based opponent for sanity-check matchups.

    Modes:
      random     — uniform over legal actions
      fold       — always fold; fall back to check_call when fold isn't legal
      allin      — always go all_in; fall back to raise_pot, then check_call
      check_call — always check or call

    No GPU, no prompt, no parse error. `decide` is the only method invoked
    by the harness; rlcard `step` / `eval_step` are wired through for
    compatibility.
    """
    use_raw = False

    def __init__(self, player_id: int, mode: str):
        self.player_id = player_id
        self.mode = mode
        self.stats = {"calls": 0, "parse_errors": 0}
        self._rng = random.Random(20260603 + player_id)

    def _pick(self, legal: list[int]) -> int:
        if self.mode == "random":
            return self._rng.choice(legal)
        if self.mode == "fold":
            if ACTION_FOLD in legal:
                return ACTION_FOLD
            return ACTION_CHECK_CALL if ACTION_CHECK_CALL in legal else legal[0]
        if self.mode == "allin":
            for a in (ACTION_ALLIN, ACTION_RAISE_POT, ACTION_RAISE_HALF, ACTION_CHECK_CALL):
                if a in legal:
                    return a
            return legal[0]
        if self.mode == "check_call":
            if ACTION_CHECK_CALL in legal:
                return ACTION_CHECK_CALL
            return legal[0]
        raise ValueError(f"unknown rule mode: {self.mode!r}")

    def decide(self, state: dict, event_log: list, player_id: int | None = None) -> int:
        legal = list(state["legal_actions"].keys())
        action = self._pick(legal)
        self.stats["calls"] += 1
        return action

    def step(self, state: dict) -> int:
        return self.decide(state, [])

    def eval_step(self, state: dict) -> tuple[int, dict]:
        return self.decide(state, []), {}


def make_agent(spec: str, player_id: int, prompt_format: str = "gtow",
               hf_8bit: bool = False):
    """
    Build an agent from a backend spec string:
      anthropic:claude-sonnet-4-6
      openai:gpt-5                        (public OpenAI API)
      azure:DeepSeek-V4-Pro               (Azure AI Foundry; model = deployment name)
      digitalocean:llama3.3-70b-instruct  (DigitalOcean Gradient AI inference)
      hf:/home/jevon/sft-v2-full/merged   (local path or HF Hub id)
    `do:` is accepted as an alias for `digitalocean:`.
    hf_8bit loads HF models in 8-bit (lets two 8B models fit one 24 GB GPU).
    """
    backend, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"agent spec must be 'backend:model', got: {spec!r}")
    if backend == "anthropic":
        return LLMAgent(player_id, model, prompt_format)
    if backend == "openai":
        return OpenAIAgent(player_id, model, prompt_format, provider="openai")
    if backend == "azure":
        return OpenAIAgent(player_id, model, prompt_format, provider="azure")
    if backend in ("digitalocean", "do"):
        return OpenAIAgent(player_id, model, prompt_format, provider="digitalocean")
    if backend == "hf":
        return HFLocalAgent(player_id, model, prompt_format, load_8bit=hf_8bit)
    if backend == "rule":
        return RuleAgent(player_id, model)
    raise ValueError(
        f"unknown agent backend: {backend!r} "
        "(use anthropic|openai|azure|digitalocean|hf|rule)")


# ---------------------------------------------------------------------------
# Prompt / action helpers
# ---------------------------------------------------------------------------

def _obs_to_text(raw_obs: dict, player_id: int) -> str:
    hand       = raw_obs.get("hand", [])
    board      = raw_obs.get("public_cards", [])
    my_chips   = raw_obs.get("my_chips", 0)
    all_chips  = raw_obs.get("all_chips", [])
    legal      = raw_obs.get("legal_actions", [])

    # legal_actions are rlcard Action enum members, not strings.
    legal_str = ", ".join(str(getattr(a, "name", a)).lower() for a in legal)

    return (
        f"You are Player {player_id}.\n"
        f"Your hole cards: {' '.join(hand) if hand else 'unknown'}\n"
        f"Board: {' '.join(board) if board else '(none)'}\n"
        f"Pot: {sum(all_chips) if all_chips else 0} chips\n"
        f"Your chips in pot: {my_chips}\n"
        f"Legal actions: {legal_str}"
    )


def _parse_action(text: str, legal_action_ids: list[int]) -> int:
    text = text.strip().lower()
    name_to_id = {v: k for k, v in ACTION_NAMES.items()}

    for name, aid in name_to_id.items():
        if name in text and aid in legal_action_ids:
            return aid

    if "fold" in text and ACTION_FOLD in legal_action_ids:
        return ACTION_FOLD
    if re.search(r"all[\s_-]?in|shove", text) and ACTION_ALLIN in legal_action_ids:
        return ACTION_ALLIN
    if "raise" in text:
        for candidate in [ACTION_RAISE_HALF, ACTION_RAISE_POT, ACTION_ALLIN]:
            if candidate in legal_action_ids:
                return candidate
    if ("call" in text or "check" in text) and ACTION_CHECK_CALL in legal_action_ids:
        return ACTION_CHECK_CALL

    for default in [ACTION_CHECK_CALL, ACTION_FOLD]:
        if default in legal_action_ids:
            return default
    return legal_action_ids[0]


# ---------------------------------------------------------------------------
# GTOW prompt converter
# ---------------------------------------------------------------------------
# Renders an rlcard state in the GTO Wizard HUNL natural-language format the
# local model was fine-tuned on (gtow_examples_v3 / training_v3): blinds in
# 50/100 units, an NL action history, holding spelled out, and an
# <action></action> reply.  rlcard runs a 1/2-blind game, so chip counts are
# scaled x50 (SB 50, BB 100, 5000 start) to match trained units — a uniform
# scale leaves every strategic ratio (pot odds, SPR) unchanged.
#
# Caveat: rlcard's stacks are 50BB deep and betting is abstracted to 5 actions
# (fold / check-call / half-pot / pot / all-in); the GTOW model trained on
# 200BB continuous-bet data.  The converter fixes the *format* mismatch, not
# the abstraction gap.

GTOW_SYSTEM_PROMPT = ("You are an expert poker player. Respond with your "
                      "action in <action></action> tags.")

CHIP_SCALE = 50   # rlcard chip -> GTOW chip (big blind: 2 -> 100)

_RANK_NAME = {"A": "Ace", "K": "King", "Q": "Queen", "J": "Jack", "T": "Ten",
              "9": "Nine", "8": "Eight", "7": "Seven", "6": "Six", "5": "Five",
              "4": "Four", "3": "Three", "2": "Two"}
_SUIT_NAME = {"S": "Spade", "H": "Heart", "D": "Diamond", "C": "Club"}

_STREET_PAST = {"Stage.PREFLOP": "Before the flop", "Stage.FLOP": "On the flop",
                "Stage.TURN": "On the turn", "Stage.RIVER": "On the river"}
_STREET_NOW  = {"Stage.PREFLOP": "before the flop", "Stage.FLOP": "on the flop",
                "Stage.TURN": "on the turn", "Stage.RIVER": "on the river"}
_STREET_ORDER = ["Stage.PREFLOP", "Stage.FLOP", "Stage.TURN", "Stage.RIVER"]

_ACTION_TAG_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.I | re.S)


def _card_name(card: str) -> str:
    """rlcard card 'HK' -> 'King of Heart'."""
    return f"{_RANK_NAME[card[1]]} of {_SUIT_NAME[card[0]]}"


def _gtow_prompt(state: dict, player_id: int, event_log: list) -> str:
    """Build the GTO Wizard-format decision prompt for player_id."""
    obs       = state["raw_obs"]
    hand      = obs["hand"]
    board     = obs["public_cards"]
    legal     = list(state["legal_actions"].keys())
    all_chips = [int(c) for c in obs["all_chips"]]
    pot       = int(obs["pot"])
    stage     = str(obs["stage"])
    stakes    = obs.get("stakes")
    if stakes:
        my_stack_raw = int(stakes[player_id])
        init_raw     = my_stack_raw + all_chips[player_id]   # stakes + committed
    else:
        init_raw     = 400
        my_stack_raw = init_raw - all_chips[player_id]

    def sc(x) -> int:                       # rlcard chips -> GTOW chips
        return int(round(float(x))) * CHIP_SCALE

    # SB acts first preflop in HU — that's the first event (or, on the very
    # first decision, the player to act).
    sb_player = event_log[0]["player"] if event_log else player_id
    pos = {sb_player: "SB", 1 - sb_player: "BB"}

    holding = " and ".join(_card_name(c) for c in hand)

    # --- action history, grouped by street -------------------------------
    by_street: dict[str, list[str]] = {}
    for ev in event_log:
        who    = pos[ev["player"]]
        before = ev["chips_before"][ev["player"]]
        after  = ev["chips_after"][ev["player"]]
        added  = after - before
        act    = ev["action"]
        if act == ACTION_FOLD:
            phrase = f"{who} folded"
        elif act == ACTION_CHECK_CALL:
            phrase = f"{who} called {sc(added)} chips" if added > 0 else f"{who} checked"
        elif act == ACTION_ALLIN:
            phrase = f"{who} went all-in for {sc(after)} chips"
        else:  # half-pot / pot raise
            prior_aggression = any(
                e["action"] in (ACTION_RAISE_HALF, ACTION_RAISE_POT, ACTION_ALLIN)
                for e in event_log
                if e["street"] == ev["street"] and e is not ev
                and event_log.index(e) < event_log.index(ev)
            )
            # Training data phrases preflop opens / re-raises as "raise <total>"
            # and a first postflop aggression as "bet <total>".
            verb = "raise" if prior_aggression or ev["street"] == "Stage.PREFLOP" else "bet"
            phrase = f"{who} {verb} {sc(after)} chips"
        by_street.setdefault(ev["street"], []).append(phrase)

    history = "\n".join(
        f"{_STREET_PAST[s]}, {'; '.join(by_street[s])}."
        for s in _STREET_ORDER if s in by_street
    )

    # --- current decision -------------------------------------------------
    to_call = max(all_chips) - all_chips[player_id]
    legal_words = []
    if ACTION_CHECK_CALL in legal:
        legal_words.append("check" if to_call == 0 else "call")
    if ACTION_FOLD in legal:
        legal_words.append("fold")
    if any(a in legal for a in (ACTION_RAISE_HALF, ACTION_RAISE_POT, ACTION_ALLIN)):
        legal_words.append("bet/raise")

    # NOTE: training-time prompts (prepare_training_data.py / format_prompt)
    # never emit a standalone "The board is [...]" line — board cards are
    # embedded in the per-street narrative ("The flop comes Two of Spade,
    # ..."). Emitting this extra line at inference creates an OOD prompt
    # shape that the v3 LoRA, with very low final eval_entropy (~0.054),
    # proved brittle to — see the 5/24/26 v3-vs-PokerBench post-mortem
    # (-122 bb/100 vs +19 for v2 on the same seeds). Leave the line empty
    # so the inference prompt matches the training distribution; the board
    # still appears in the action narrative whenever the street has any
    # action recorded.
    board_line = ""

    bet_line = ""
    if "bet/raise" in legal_words:
        # Min raise-to ≈ twice the largest amount committed so far (a
        # min-reraise); capped by the remaining stack.
        bet_min = min(sc(2 * max(all_chips)), sc(my_stack_raw))
        bet_max = sc(my_stack_raw)
        bet_line = (f"If you bet or raise, the amount must be between {bet_min} "
                    f"and {bet_max} chips (your stack is {bet_max} chips).\n")

    prompt = (
        "You are a specialist in playing Heads Up No Limit Texas Holdem. The "
        "following will be a game scenario and you need to make the optimal "
        "decision.\n\n"
        "Here is a game summary:\n\n"
        f"The small blind is {CHIP_SCALE} chips and the big blind is "
        f"{2 * CHIP_SCALE} chips. Everyone started with {sc(init_raw)} chips.\n"
        "The player positions involved in this game are BB, SB.\n"
        f"In this hand, your position is {pos[player_id]}, and your holding "
        f"is [{holding}].\n"
    )
    if history:
        prompt += history + "\n"
    prompt += (
        f"\n\nNow it is your turn to make a move {_STREET_NOW[stage]}.\n"
        f"{board_line}"
        f"To remind you, the current pot size is {sc(pot)} chips, and your "
        f"holding is [{holding}].\n"
        f"Your current stack: {sc(my_stack_raw)} chips.\n"
        f"Legal actions: {', '.join(legal_words)}.\n"
        f"{bet_line}"
        "\nDecide on an action based on the strength of your hand on this "
        "board, your position, and actions before you. Do not explain your "
        "answer.\nYour optimal action is:"
    )
    return prompt


def _parse_gtow_action(text: str, state: dict) -> tuple[int, bool]:
    """
    Parse a GTOW-style <action>…</action> reply into an rlcard action id.
    A continuous bet size is snapped to the nearest discrete rlcard raise
    by its ratio to the current pot.  Returns (action_id, parsed_ok).
    """
    legal = list(state["legal_actions"].keys())
    m = _ACTION_TAG_RE.search(text or "")
    inner = (m.group(1) if m else (text or "")).strip().lower()
    ok = m is not None

    obs       = state["raw_obs"]
    pot       = int(obs["pot"])
    all_chips = [int(c) for c in obs["all_chips"]]
    cp        = int(obs.get("current_player", 0))
    stakes    = obs.get("stakes")
    # Full stack of the acting player = remaining + already committed.
    full_stack = (int(stakes[cp]) + all_chips[cp]) if stakes else None

    is_allin = bool(re.search(r"all[\s_-]?in|shove", inner))

    if "fold" in inner and ACTION_FOLD in legal:
        return ACTION_FOLD, ok
    if is_allin and ACTION_ALLIN in legal:
        return ACTION_ALLIN, ok
    if "bet" in inner or "raise" in inner:
        num = re.search(r"(\d[\d,]*)", inner)
        if num:
            # GTOW reply gives a raise-TO total in GTOW chips; convert to
            # rlcard chips.  Snap to a discrete rlcard action:
            #   - ALL_IN only when the target is (nearly) the whole stack —
            #     gated on the STACK, never on the tiny preflop pot.
            #   - otherwise a normal raise: large-vs-pot -> pot raise,
            #     else half-pot raise.
            amount_raw = int(num.group(1).replace(",", "")) / CHIP_SCALE
            if (full_stack and amount_raw >= 0.85 * full_stack
                    and ACTION_ALLIN in legal):
                return ACTION_ALLIN, ok
            if pot > 0 and amount_raw >= 1.5 * pot and ACTION_RAISE_POT in legal:
                return ACTION_RAISE_POT, ok
            if ACTION_RAISE_HALF in legal:
                return ACTION_RAISE_HALF, ok
        for cand in (ACTION_RAISE_HALF, ACTION_RAISE_POT, ACTION_ALLIN):
            if cand in legal:
                return cand, ok
    if ("call" in inner or "check" in inner) and ACTION_CHECK_CALL in legal:
        return ACTION_CHECK_CALL, ok

    # unparseable — fall back to the safest legal action
    for default in (ACTION_CHECK_CALL, ACTION_FOLD):
        if default in legal:
            return default, False
    return legal[0], False


# ---------------------------------------------------------------------------
# Hand play loop
# ---------------------------------------------------------------------------

def play_hand(env, agents):
    """
    Play one hand by manually stepping the env (replicating env.run()'s
    trajectory structure) while also recording an ordered action event log
    that _gtow_prompt needs to render the NL hand history.

    Returns (trajectories, payoffs, event_log).
    """
    trajectories = [[], []]
    state, pid = env.reset()
    trajectories[pid].append(state)
    event_log: list[dict] = []

    while not env.is_over():
        chips_before = [int(c) for c in state["raw_obs"]["all_chips"]]
        street       = str(state["raw_obs"]["stage"])

        action = agents[pid].decide(state, event_log, player_id=pid)
        trajectories[pid].append(action)

        next_state, next_pid = env.step(action)
        chips_after = [int(c) for c in next_state["raw_obs"]["all_chips"]]
        event_log.append({
            "player": pid, "action": action, "street": street,
            "chips_before": chips_before, "chips_after": chips_after,
        })

        state, pid = next_state, next_pid
        if not env.is_over():
            trajectories[pid].append(state)

    # Terminal state appended to every player's trajectory (matches env.run()).
    for p in range(2):
        trajectories[p].append(env.get_state(p))

    return trajectories, env.get_payoffs(), event_log


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _make_env(seed: int, args):
    return rlcard.make("no-limit-holdem", config={
        "seed": seed,
        "game_num_players": 2,
        "chips_for_each": args.start_bb * BB,
    })


def _hand_record(hand_no, seed, trajectories, event_log, payoffs, adj0,
                 settled, extra=None) -> dict:
    """Build one raw per-hand JSON record."""
    rec = {
        "hand": hand_no,
        "seed": seed,
        "payoff_chips": [round(float(payoffs[0]), 2), round(float(payoffs[1]), 2)],
        "payoff_bb": [payoffs[0] / BB, payoffs[1] / BB],
        "ev_adjustment_chips": adj0,
        "ev_adjusted_bb_p0": (payoffs[0] - adj0) / BB,
        "allin_settled": settled,
        "hole_cards": [trajectories[0][0]["raw_obs"]["hand"],
                       trajectories[1][0]["raw_obs"]["hand"]],
        "final_board": trajectories[0][-1]["raw_obs"]["public_cards"],
        "actions": [
            {"player": e["player"],
             "action_name": ACTION_NAMES.get(e["action"], str(e["action"])),
             "street": e["street"].replace("Stage.", ""),
             "chips_before": e["chips_before"],
             "chips_after": e["chips_after"]}
            for e in event_log
        ],
    }
    if extra:
        rec.update(extra)
    return rec


def _play_one(seed: int, agents: list, args):
    """Play one hand. Applies all-in equity settlement when --allin-equity is
    set. Returns (payoffs, trajectories, event_log, settled)."""
    trajectories, payoffs, event_log = play_hand(_make_env(seed, args), agents)
    payoffs = [float(payoffs[0]), float(payoffs[1])]
    settled = False
    if getattr(args, "allin_equity", False):
        sp = _settle_allin(trajectories, event_log)
        if sp is not None:
            payoffs = sp
            settled = True
    return payoffs, trajectories, event_log, settled


def _play_indexed_hand(hand_idx: int, agents: list, args) -> tuple:
    """Play hand #hand_idx in its own rlcard env (each hand seeded distinctly).
    Returns (hand_idx, payoffs, ev_adj_list, [raw_record])."""
    seed = args.seed + hand_idx
    payoffs, traj, evlog, settled = _play_one(seed, agents, args)
    adj0 = 0.0 if settled else _ev_adjustment(traj, player_id=0)
    rec = _hand_record(hand_idx + 1, seed, traj, evlog, payoffs, adj0, settled)
    return hand_idx, payoffs, [adj0, -adj0], [rec]


def _play_duplicate_pair(deal_idx: int, agents: list, args) -> tuple:
    """Play deal #deal_idx as a mirrored pair: the same seed (⇒ identical hole
    cards + board) is played twice with the seats swapped. The card-dealing
    luck is symmetric across the pair and cancels in the paired difference.

    Returns (deal_idx, per_hand_payoffs, ev_adj_list, [rec_run0, rec_run1]),
    where the payoffs/adjustments are per-hand-equivalent (deal total / 2)."""
    seed = args.seed + deal_idx
    A, B = agents

    pay1, traj1, ev1, set1 = _play_one(seed, [A, B], args)   # A=seat0, B=seat1
    pay2, traj2, ev2, set2 = _play_one(seed, [B, A], args)   # B=seat0, A=seat1

    a_total = pay1[0] + pay2[1]      # A's chips across both runs
    b_total = pay1[1] + pay2[0]      # B's chips (== -a_total, zero-sum)

    adj_a = (0.0 if set1 else _ev_adjustment(traj1, 0)) \
          + (0.0 if set2 else _ev_adjustment(traj2, 1))

    # Per-hand-equivalent values: a deal is 2 hands, and a deal is the
    # independent unit for the variance / CI.
    deal_payoffs = [a_total / 2.0, b_total / 2.0]
    deal_adj     = [adj_a / 2.0, -adj_a / 2.0]

    adj1 = 0.0 if set1 else _ev_adjustment(traj1, 0)
    adj2 = 0.0 if set2 else _ev_adjustment(traj2, 0)
    recs = [
        _hand_record(deal_idx + 1, seed, traj1, ev1, pay1, adj1, set1,
                     extra={"deal": deal_idx + 1, "mirror": 0}),
        _hand_record(deal_idx + 1, seed, traj2, ev2, pay2, adj2, set2,
                     extra={"deal": deal_idx + 1, "mirror": 1}),
    ]
    return deal_idx, deal_payoffs, deal_adj, recs


def _completed_units(records: list, duplicate: bool) -> set:
    """Unit indices already fully present in a list of hand records."""
    if not duplicate:
        return {r["hand"] - 1 for r in records if "hand" in r}
    seen: dict[int, set] = {}
    for r in records:
        if "deal" in r and "mirror" in r:
            seen.setdefault(r["deal"] - 1, set()).add(r["mirror"])
    return {d for d, ms in seen.items() if {0, 1} <= ms}


def _results_from_records(records: list, duplicate: bool) -> dict:
    """Rebuild {unit_idx: (payoffs, ev_adj_list)} from hand records — used to
    recompute stats, including after a resume."""
    def _adj0(r):
        a = r.get("ev_adjustment_chips", 0.0)
        return a[0] if isinstance(a, list) else a

    if not duplicate:
        out = {}
        for r in records:
            if "hand" not in r:
                continue
            a0 = _adj0(r)
            out[r["hand"] - 1] = (
                [float(r["payoff_chips"][0]), float(r["payoff_chips"][1])],
                [a0, -a0])
        return out

    by_deal: dict[int, dict] = {}
    for r in records:
        if "deal" in r and "mirror" in r:
            by_deal.setdefault(r["deal"] - 1, {})[r["mirror"]] = r
    out = {}
    for d, ms in by_deal.items():
        if not ({0, 1} <= set(ms)):
            continue                                  # half-written deal
        m0, m1 = ms[0], ms[1]                         # run [A,B] and [B,A]
        a_total = m0["payoff_chips"][0] + m1["payoff_chips"][1]
        b_total = m0["payoff_chips"][1] + m1["payoff_chips"][0]
        adj_a = _adj0(m0) - _adj0(m1)                 # A=seat0 run0, seat1 run1
        out[d] = ([a_total / 2.0, b_total / 2.0], [adj_a / 2.0, -adj_a / 2.0])
    return out


def run(args):
    set_seed(args.seed)

    # An explicit --agent spec wins; otherwise fall back to --model (anthropic).
    spec0 = args.agent0 or f"anthropic:{args.model0}"
    spec1 = args.agent1 or f"anthropic:{args.model1}"
    labels = [spec0, spec1]
    agents = [make_agent(spec0, 0, args.prompt_format, args.hf_8bit),
              make_agent(spec1, 1, args.prompt_format, args.hf_8bit)]
    # Optional preflop GTO chart override per seat — only meaningful for LLM
    # agents, but harmless on rule agents (the flag is just ignored).
    if getattr(args, "p0_preflop_tool", False):
        agents[0].preflop_tool = True
    if getattr(args, "p1_preflop_tool", False):
        agents[1].preflop_tool = True

    # Duplicate mode: the unit of work is a mirrored "deal" (2 hands, seats
    # swapped); otherwise it is a single hand.
    unit_fn   = _play_duplicate_pair if args.duplicate else _play_indexed_hand
    unit_word = "deal" if args.duplicate else "hand"

    header = [
        f"# LLM vs LLM — No-Limit HU Hold'em",
        f"# date         : {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"# prompt format: {args.prompt_format}",
        f"# seed         : {args.seed}",
        f"# concurrency   : {args.concurrency}",
        f"# mode          : {'duplicate (mirrored pairs)' if args.duplicate else 'single hands'}",
        f"# allin-equity  : {args.allin_equity}",
        f"# Player 0     : {spec0}",
        f"# Player 1     : {spec1}",
        "",
    ]
    for line in header:
        print(line)

    # ---- resume: load any already-completed units from hands.jsonl ----------
    hands_path = (os.path.join(args.output_dir, "hands.jsonl")
                  if args.output_dir else None)
    prior_records: list = []
    if hands_path and os.path.exists(hands_path):
        if args.fresh:
            os.remove(hands_path)
            print(f"--fresh: removed existing {hands_path}")
        else:
            with open(hands_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        prior_records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass                       # tolerate a truncated tail
    done = _completed_units(prior_records, args.duplicate)
    if done:
        print(f"Resuming: {len(done)} {unit_word}(s) already in {hands_path}; "
              f"{max(0, args.num_hands - len(done))} to go")
    todo = [i for i in range(args.num_hands) if i not in done]

    # ---- incremental writer: append each unit's records the moment it
    #      finishes + flush, so a crash/Ctrl-C never loses completed work -----
    writer = None
    if hands_path:
        os.makedirs(args.output_dir, exist_ok=True)
        writer = open(hands_path, "a")
    write_lock = threading.Lock()

    def _emit(recs: list) -> None:
        if writer is not None:
            with write_lock:                       # one unit's recs together
                writer.write("".join(json.dumps(r) + "\n" for r in recs))
                writer.flush()

    new_records: list = []
    interrupted = False
    t0 = time.time()

    def _report(final: bool) -> list:
        """Recompute stats from every record collected so far; write
        selfplay.log + stats.json (and, when final, the cleaned hands.jsonl or
        single-file output). Return the printable summary block.

        Called periodically (every --checkpoint units) and once at the end, so
        a crash leaves recent stats on disk and the run shows progress."""
        all_recs = prior_records + new_records
        results  = _results_from_records(all_recs, args.duplicate)
        results  = {i: v for i, v in results.items() if i < args.num_hands}

        rstats = SessionStats()
        per_unit: list = []
        for idx in sorted(results):
            payoffs, ev_adj = results[idx]
            rstats.record(payoffs, ev_adj)
            r = rstats._results[0][-1]
            per_unit.append(
                f"{unit_word.capitalize()} {idx + 1:4d} | "
                f"chips: {payoffs[0]:+7.1f}/{payoffs[1]:+7.1f}  "
                f"bb: {r.bb:+7.1f}  ev_adj_bb: {r.ev_adjusted_bb:+7.1f}")

        el      = time.time() - t0
        n_units = len(results)
        sess    = len(new_records) // (2 if args.duplicate else 1)
        rate    = sess / el if el > 0 else 0.0
        timing  = (f"[{n_units}/{args.num_hands} {unit_word}s done | {sess} this "
                   f"session | {el:.0f}s | {rate*60:.1f} {unit_word}s/min"
                   f"{' | INTERRUPTED' if interrupted else ''}]")
        summary = rstats.summary_lines(labels, unit=unit_word)
        calls   = [f"  P{p} LLM calls this session: {a.stats['calls']}  "
                   f"parse_errors: {a.stats['parse_errors']}"
                   for p, a in enumerate(agents)]
        block   = [timing, *summary, *calls]

        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            with open(os.path.join(args.output_dir, "selfplay.log"), "w") as f:
                f.write("\n".join([*header, *per_unit, "", *block]) + "\n")
            stats_obj = {
                "date":          datetime.datetime.now().isoformat(timespec="seconds"),
                "final":         final,
                "interrupted":   interrupted,
                "config": {
                    "num_hands":     args.num_hands,
                    "concurrency":   args.concurrency,
                    "seed":          args.seed,
                    "start_bb":      args.start_bb,
                    "prompt_format": args.prompt_format,
                    "duplicate":     args.duplicate,
                    "allin_equity":  args.allin_equity,
                    "unit":          unit_word,
                },
                "players":          {"0": spec0, "1": spec1},
                "units_completed":  n_units,
                "units_requested":  args.num_hands,
                "session_wall_sec": round(el, 1),
                "llm_calls_session": {"player_0": dict(agents[0].stats),
                                      "player_1": dict(agents[1].stats)},
                "player_0": rstats.summary(0),
                "player_1": rstats.summary(1),
            }
            with open(os.path.join(args.output_dir, "stats.json"), "w") as f:
                json.dump(stats_obj, f, indent=2)
            if final:                       # rewrite hands.jsonl clean (dedup+sort)
                key = ((lambda r: (r.get("deal"), r.get("mirror")))
                       if args.duplicate else (lambda r: r.get("hand")))
                dd = {key(r): r for r in all_recs if key(r) is not None}
                with open(hands_path, "w") as f:
                    for k in sorted(dd):
                        f.write(json.dumps(dd[k]) + "\n")
        elif final:
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            with open(args.output, "w") as f:
                f.write("\n".join([*header, *per_unit, "", *block]) + "\n")
        return block

    done_count = len(done)              # counts resumed units too
    ckpt = max(0, args.checkpoint)

    def _maybe_checkpoint() -> None:
        if ckpt and done_count % ckpt == 0:
            tqdm.write(f"\n{'='*64}\nCHECKPOINT — {done_count} {unit_word}s done\n"
                       + "\n".join(_report(final=False)))

    try:
        if args.concurrency <= 1:
            for i in tqdm(todo, desc=f"{unit_word}s", unit=unit_word):
                _, _, _, recs = unit_fn(i, agents, args)
                _emit(recs)
                new_records.extend(recs)
                done_count += 1
                _maybe_checkpoint()
        else:
            ex = concurrent.futures.ThreadPoolExecutor(args.concurrency)
            futures = {ex.submit(unit_fn, i, agents, args): i for i in todo}
            try:
                for fut in tqdm(concurrent.futures.as_completed(futures),
                                total=len(todo), desc=f"{unit_word}s", unit=unit_word):
                    _, _, _, recs = fut.result()
                    _emit(recs)
                    new_records.extend(recs)
                    done_count += 1
                    _maybe_checkpoint()
            finally:
                ex.shutdown(wait=False, cancel_futures=True)
    except KeyboardInterrupt:
        interrupted = True
        print(f"\nInterrupted — finished {unit_word}s are saved"
              f"{f' in {hands_path}' if hands_path else ''}. "
              f"Rerun the same command to resume.", flush=True)
    finally:
        if writer is not None:
            writer.close()

    # ---- final report ------------------------------------------------------
    block = _report(final=True)
    for line in ["", f"{'='*64}", "FINAL", *block]:
        print(line)
    if args.output_dir:
        print(f"\nWrote {args.output_dir}/selfplay.log, {hands_path}, "
              f"{args.output_dir}/stats.json")
    else:
        print(f"\nResults written to {args.output}  "
              f"(use --output-dir for incremental/resumable runs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("LLM vs LLM — No-Limit HU Hold'em")
    parser.add_argument("--num-hands", type=int, default=10,
                        help="Number of hands — or, with --duplicate, number of "
                             "mirrored deals (each deal is 2 hands).")
    # Backend specs: 'anthropic:claude-sonnet-4-6', 'openai:gpt-5',
    # 'hf:/path/to/model'. If unset, falls back to --model{0,1} via anthropic.
    parser.add_argument("--agent0", type=str, default=None)
    parser.add_argument("--agent1", type=str, default=None)
    parser.add_argument("--model0", type=str, default="claude-sonnet-4-6")
    parser.add_argument("--model1", type=str, default="claude-sonnet-4-6")
    parser.add_argument("--prompt-format", choices=["gtow", "simple"],
                        default="gtow",
                        help="gtow: GTO Wizard NL narrative (local-model trained "
                             "format); simple: terse state dump.")
    parser.add_argument("--start-bb", type=int, default=200,
                        help="Starting stack in big blinds (200 matches the "
                             "GTOW training data; rlcard default is 50).")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Number of hands to play in parallel. The shared "
                             "local model serialises GPU work; GPT-5 API waits "
                             "overlap. 1 = serial.")
    parser.add_argument("--p0-preflop-tool", action="store_true",
                        help="Route P0's preflop decisions to gto_lookup.preflop "
                             "(the HU 200BB range chart). LLM still handles postflop.")
    parser.add_argument("--p1-preflop-tool", action="store_true",
                        help="Same as --p0-preflop-tool but for P1.")
    parser.add_argument("--hf-8bit", action="store_true",
                        help="Load HF models in 8-bit (bitsandbytes) — needed "
                             "to fit two 8B models on one 24GB GPU.")
    parser.add_argument("--duplicate", action="store_true",
                        help="Duplicate/mirrored hands: play each deal twice "
                             "with seats swapped (same cards). Card-dealing "
                             "luck cancels in the paired difference — large "
                             "variance reduction. --num-hands counts deals.")
    parser.add_argument("--allin-equity", action="store_true",
                        help="Settle all-in pots by exact treys equity instead "
                             "of a random board runout — removes runout "
                             "variance for the highest-variance pots.")
    parser.add_argument("--seed",   type=int, default=42)
    parser.add_argument("--output", type=str,
                        default=f"logs/llm_vs_llm_"
                                f"{datetime.datetime.now():%Y%m%d_%H%M%S}.txt",
                        help="Single-file output path (used when --output-dir unset).")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Experiment folder. If set, hands.jsonl is written "
                             "incrementally (crash-safe) and a rerun auto-resumes "
                             "from it; selfplay.log + stats.json written at finish.")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore an existing hands.jsonl in --output-dir and "
                             "start over (default: resume, skipping done units).")
    parser.add_argument("--checkpoint", type=int, default=50,
                        help="Every N completed units, print stats-so-far and "
                             "rewrite selfplay.log + stats.json. 0 disables.")
    args = parser.parse_args()
    run(args)
