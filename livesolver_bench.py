"""Play HU 200BB hands against the GTO Wizard API using LiveSolver postflop GTO.

Strategy:
  - Preflop: fixed simple policy (SB min-opens, BB calls/checks, never 3-bet).
    This keeps us in the SRP matchup postflop, which is the most common spot.
  - Postflop: query LiveSolver for the GTO strategy at the current node.

The Rust solver subprocess is single-instance and stateful (one solve cached
at a time), so concurrency is fixed to 1. SRP solves take ~140s, so a session
of N hands takes roughly N × (140s + decision overhead).

Press Ctrl+C to stop. Logs land under `logs/livesolver/` alongside per-decision
solver traces (`*_solver.jsonl`) and the standard API/text logs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

_ROOT = Path(__file__).resolve().parent
_API_SRC = _ROOT / "researcher-api-client" / "src"
if _API_SRC.is_dir():
    sys.path.insert(0, str(_API_SRC))

from models import ActRequest, GameServiceResponse  # noqa: E402

# Reuse the live-play module's HTTP retry + stats + resume infrastructure so
# we don't reinvent the API plumbing. Only the per-decision agent differs.
import gtowizard_live_play_local_model as live_play  # noqa: E402
from gtowizard_live_play_local_model import (  # noqa: E402
    _GAME,
    _Stats,
    _allocate_log_paths,
    _list_in_progress,
    _log_api_response,
    _post_json,
    _setup_logging,
)

# Solver wrapper lives in a sibling package (`pip install -e postflop-solver`).
from solver_wrapper import LiveSolver, LiveSolverError  # noqa: E402

_DEFAULT_API_URL = "https://researcher.gtowizard.com"
log = logging.getLogger("livesolver_bench")

# Per-decision solver trace; populated from main()
_solver_log_path: Path | None = None
_solver_log_lock = threading.Lock()


def _log_solver_trace(record: dict) -> None:
    if _solver_log_path is None:
        return
    with _solver_log_lock:
        with _solver_log_path.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")


# ── action history → solver path ───────────────────────────────────────────────


def _split_streets(history: list[str]) -> list[list[str]]:
    """Split GTOW action_history by '_' separators.

    Returns one list per started street (whether complete or in-progress). The
    final element is the *current* street's actions (possibly empty if the
    chance card was just dealt and no one has acted yet).
    """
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


def _derive_matchup(preflop: list[str]) -> str:
    """Infer the postflop matchup from the completed preflop action sequence.

    HU 200BB preflop: SB acts first. A bet token (`bX`) is a raise/3-bet/4-bet;
    a call (`c`) closes the action. We don't handle limped pots or all-in
    preflop here — the caller falls back to a safe action in that case.
    """
    bets = sum(1 for t in preflop if t.startswith("b"))
    closed_with_call = any(t == "c" for t in preflop)
    if not closed_with_call:
        raise ValueError(f"preflop not closed with a call: {preflop}")
    if bets == 1:
        return "SRP"
    if bets == 2:
        return "3BP"
    if bets == 3:
        return "4BP"
    raise ValueError(f"unsupported preflop pattern ({bets} bets): {preflop}")


def _tok_to_solver(tok: str) -> str:
    """Convert one GTOW token to a LiveSolver action string.

    Bet tokens like `b1650` are passed as `"bet 1650"` (chip amount). Whether
    the chip count is street-cumulative vs hand-cumulative matters for size
    matching — LiveSolver snaps to the nearest available node and notes the
    delta in `result.notes`, so a mismatch degrades to "closest size used"
    rather than a hard failure.
    """
    if tok == "f":
        return "fold"
    if tok == "c":
        return "call"
    if tok == "k":
        return "check"
    if tok.startswith("b"):
        amt = tok[1:]
        return f"bet {amt}"
    raise ValueError(f"unknown GTOW token: {tok!r}")


def _parse_board(board: str) -> list[str]:
    """API returns board as a flat string like "3d8hTc"; split into 2-char cards."""
    if not board:
        return []
    return [board[i:i + 2] for i in range(0, len(board), 2)]


def _build_query_kwargs(gs) -> dict:
    """Pack the postflop path through the game tree into LiveSolver kwargs."""
    streets = _split_streets(gs.action_history)
    # streets[0] = preflop (completed by definition once we're postflop)
    flop_actions = [_tok_to_solver(t) for t in (streets[1] if len(streets) > 1 else [])]
    turn_actions = [_tok_to_solver(t) for t in (streets[2] if len(streets) > 2 else [])]
    river_actions = [_tok_to_solver(t) for t in (streets[3] if len(streets) > 3 else [])]

    cards = _parse_board(gs.board_cards)
    turn_card = cards[3] if len(cards) >= 4 else None
    river_card = cards[4] if len(cards) >= 5 else None

    return {
        "flop_actions": flop_actions,
        "turn": turn_card,
        "turn_actions": turn_actions,
        "river": river_card,
        "river_actions": river_actions,
    }


def _solver_action_to_act_request(af, gs) -> ActRequest:
    """Translate a LiveSolver ActionFrequency to a GTOW ActRequest.

    Bet/raise/allin → action='b' with chip amount; clamped downstream by
    `live_play._normalize_act` against `raise_range` and hero stack.
    """
    kind = af.action_type
    if kind == "check":
        return ActRequest(action="k")
    if kind == "fold":
        return ActRequest(action="f")
    if kind == "call":
        return ActRequest(action="c")
    if kind == "allin":
        hero = next((p for p in gs.players if p.hole_cards is not None), None)
        amount = int(hero.stack) if hero else int(af.amount_chips or 0)
        return ActRequest(action="b", amount=amount)
    if kind in ("bet", "raise"):
        amount = int(af.amount_chips) if af.amount_chips is not None else None
        if amount is None:
            raise ValueError(f"bet/raise without amount_chips: {af}")
        return ActRequest(action="b", amount=amount)
    raise ValueError(f"unknown action_type: {kind!r}")


def _safe_legal_action(gs) -> ActRequest:
    """Fallback when the solver can't be queried: check > call > fold."""
    legal = set(gs.legal_actions)
    for a in ("k", "c", "f"):
        if a in legal:
            return ActRequest(action=a)
    return ActRequest(action=sorted(legal)[0])


# ── agent ──────────────────────────────────────────────────────────────────────


def _autodetect_solver_binary() -> str | None:
    """Find the live_solver binary without requiring the user to cd anywhere.

    Search order:
      1. $LIVE_SOLVER_BINARY env var
      2. ../postflop-solver/target/release/examples/live_solver (sibling layout)
      3. ./target/release/examples/live_solver (LiveSolver's own default; CWD)
    Returns the first existing path, else None (let LiveSolver raise).
    """
    env = os.environ.get("LIVE_SOLVER_BINARY")
    if env and Path(env).is_file():
        return env
    candidates = [
        _ROOT / "solver" / "target" / "release" / "examples" / "live_solver",
        _ROOT.parent / "postflop-solver" / "target" / "release" / "examples" / "live_solver",
        Path.cwd() / "target" / "release" / "examples" / "live_solver",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


class LiveSolverAgent:
    """Per-hand decision-maker. Owns the long-lived solver subprocess."""

    def __init__(self, sample: bool = False, seed: int = 42, binary: str | None = None):
        # The live_solver subprocess loads preflop ranges from `data/` relative
        # to its CWD. Temporarily chdir into the solver root (= the directory
        # containing the `data/` dir, typically 3 levels above the binary) so
        # the spawned subprocess inherits the right CWD, then restore.
        prev_cwd = os.getcwd()
        try:
            if binary:
                # .../<solver_root>/target/release/examples/live_solver → solver_root
                solver_root = Path(binary).resolve().parents[3]
                if (solver_root / "data").is_dir():
                    os.chdir(solver_root)
            self._solver = LiveSolver(binary) if binary else LiveSolver()
        finally:
            os.chdir(prev_cwd)
        self._sample = sample
        self._rng = random.Random(seed)
        # Cache: (matchup, flop_tuple) of the currently-solved tree.
        self._cached: tuple[str, tuple[str, ...]] | None = None
        self._lock = threading.Lock()

    def close(self) -> None:
        try:
            self._solver.close()
        except Exception as exc:
            log.warning("solver close failed: %r", exc)

    def act(self, gsr: GameServiceResponse) -> ActRequest:
        gs = gsr.game_state
        hero = next((p for p in gs.players if p.hole_cards is not None), None)
        if hero is None:
            return _safe_legal_action(gs)

        if gs.street == "preflop":
            return self._preflop(gs, hero)

        with self._lock:
            return self._postflop(gsr, gs, hero)

    # --- preflop: simple fixed policy --------------------------------------

    def _preflop(self, gs, hero) -> ActRequest:
        """SB min-opens to 2.5x; BB calls a raise, but iso-raises over a limp.

        Iso-raising over a limp avoids the limped-pot postflop matchup, which
        the solver's SRP/3BP/4BP encoding doesn't model (different start pot).
        Net result: we always reach a true SRP node postflop, never 3-bet.
        """
        legal = set(gs.legal_actions)
        history = [t for t in gs.action_history if t != "_"]
        opp_limped = hero.position == "BB" and history == ["c"]

        wants_raise = hero.position == "SB" or opp_limped
        if wants_raise and "b" in legal and gs.raise_range is not None:
            lo = int(gs.raise_range.min)
            hi = min(int(gs.raise_range.max), int(hero.stack))
            target = max(lo, min(hi, 250))  # 2.5x BB = 250 chips
            return ActRequest(action="b", amount=target)
        # Close the action: BB facing a raise, or fallback.
        for a in ("c", "k", "f"):
            if a in legal:
                return ActRequest(action=a)
        return _safe_legal_action(gs)

    # --- postflop: solver query --------------------------------------------

    def _postflop(self, gsr, gs, hero) -> ActRequest:
        try:
            streets = _split_streets(gs.action_history)
            matchup = _derive_matchup(streets[0])
        except Exception as exc:
            log.warning("hand %d: cannot derive matchup (%r) — safe fallback", gsr.hand_id, exc)
            return _safe_legal_action(gs)

        flop = _parse_board(gs.board_cards)[:3]
        key = (matchup, tuple(flop))

        if self._cached != key:
            log.info("hand %d: solving %s %s …", gsr.hand_id, matchup, "".join(flop))
            t0 = time.perf_counter()
            try:
                solve_res = self._solver.solve(matchup, flop)
            except LiveSolverError as exc:
                log.error("solve failed for %s %s (%r)", matchup, flop, exc)
                return _safe_legal_action(gs)
            log.info("  solved in %.2fs (exploit %.2f%%)", time.perf_counter() - t0, solve_res.exploitability_pct)
            self._cached = key

        kw = _build_query_kwargs(gs)
        kw["hole_cards"] = hero.hole_cards
        try:
            result = self._solver.query(**kw)
        except LiveSolverError as exc:
            log.warning("hand %d: solver.query failed (%r) — safe fallback", gsr.hand_id, exc)
            _log_solver_trace({
                "hand_id": gsr.hand_id, "street": gs.street, "outcome": "query_error",
                "error": str(exc), "kwargs": {k: v for k, v in kw.items() if k != "hole_cards"},
            })
            return _safe_legal_action(gs)

        action_freq = result.sample_action(self._rng) if self._sample else result.best_action()
        try:
            act = _solver_action_to_act_request(action_freq, gs)
        except Exception as exc:
            log.warning("hand %d: could not convert %r (%r) — safe fallback", gsr.hand_id, action_freq, exc)
            return _safe_legal_action(gs)

        _log_solver_trace({
            "hand_id": gsr.hand_id,
            "street": gs.street,
            "matchup": matchup,
            "flop": flop,
            "to_act": result.to_act,
            "pot_chips": result.pot_chips,
            "spr": result.spr,
            "all_actions": [
                {"action": a.action, "type": a.action_type, "freq": a.frequency,
                 "amount_chips": a.amount_chips}
                for a in result.actions
            ],
            "chosen": {
                "action": action_freq.action, "type": action_freq.action_type,
                "freq": action_freq.frequency, "amount_chips": action_freq.amount_chips,
            },
            "act_request": act.model_dump(exclude_none=True),
            "notes": result.notes,
        })
        return act


# ── hand loop ──────────────────────────────────────────────────────────────────


def _finish_hand(client: httpx.Client, agent: LiveSolverAgent, gsr: GameServiceResponse,
                 stats: _Stats, *, label: str = "hand") -> None:
    hand_t0 = time.perf_counter()
    hand_id = gsr.hand_id
    big_blind = gsr.game.blinds[0]
    steps = 0
    total_decide = total_api = 0.0

    while not gsr.game_state.is_hand_over:
        steps += 1
        t = time.perf_counter()
        act = agent.act(gsr)
        # Reuse the live-play module's clamp/legalise so we never POST an invalid action.
        act, err = live_play._normalize_act(act, gsr.game_state)
        if err:
            log.warning("hand %d step %d: normaliser fixed action — %s", hand_id, steps, err)
        total_decide += time.perf_counter() - t

        t = time.perf_counter()
        data = _post_json(client, f"/hands/{hand_id}/act", act.model_dump(exclude_none=True))
        total_api += time.perf_counter() - t
        _log_api_response(data)
        gsr = GameServiceResponse(**data)

    t_hand = time.perf_counter() - hand_t0
    gs = gsr.game_state
    winnings_bb = (gs.winnings or 0.0) / big_blind
    aivat_bb = (gs.aivat_score or 0.0) / big_blind

    if label == "resumed":
        log.info("%s %7d | steps=%2d | win=%+7.2fbb | aivat=%+7.2fbb [not counted] | "
                 "decide=%.1fs api=%.1fs hand=%.1fs",
                 label, hand_id, steps, winnings_bb, aivat_bb, total_decide, total_api, t_hand)
        return

    n, bb_per_100, aivat_bb_per_100 = stats.record(winnings_bb, aivat_bb)
    log.info("%s %7d | steps=%2d | win=%+7.2fbb | aivat=%+7.2fbb || "
             "total=%d bb/100=%+.2f aivat_bb/100=%+.2f || decide=%.1fs api=%.1fs hand=%.1fs",
             label, hand_id, steps, winnings_bb, aivat_bb,
             n, bb_per_100, aivat_bb_per_100, total_decide, total_api, t_hand)


def _play_hand(client: httpx.Client, agent: LiveSolverAgent, stats: _Stats) -> None:
    data = _post_json(client, "/hands", {"game_name": _GAME})
    _log_api_response(data)
    gsr = GameServiceResponse(**data)
    _finish_hand(client, agent, gsr, stats)


def _resume_open_hands(client: httpx.Client, agent: LiveSolverAgent, stats: _Stats) -> None:
    """Drain any in-progress hands left from a prior run before starting fresh."""
    open_hands = _list_in_progress(client)
    if not open_hands:
        log.info("No in-progress hands to resume.")
        return
    log.info("Resuming %d in-progress hand(s) …", len(open_hands))
    for gsr in open_hands:
        try:
            _finish_hand(client, agent, gsr, stats, label="resumed")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 422:
                log.info("hand %d already over server-side — skipping", gsr.hand_id)
            else:
                log.error("failed to resume hand %d: %r", gsr.hand_id, exc)
        except Exception as exc:
            log.error("failed to resume hand %d: %r", gsr.hand_id, exc)


# ── entry point ────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", default=os.environ.get("RESEARCHER_API_KEY"),
                        help="Researcher API key (default: env RESEARCHER_API_KEY)")
    parser.add_argument("--url", default=_DEFAULT_API_URL, help="API base URL")
    parser.add_argument("--max-hands", type=int, default=None,
                        help="Stop after this many hands (default: run until Ctrl+C)")
    parser.add_argument("--sample", action="store_true",
                        help="Sample from the solver's mixed strategy "
                             "(default: pick highest-frequency action).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for action sampling")
    parser.add_argument("--log-dir", default="logs/livesolver",
                        help="Directory for run logs (default: logs/livesolver/)")
    parser.add_argument("--log-name", default="HUNL200BB_livesolver",
                        help="Base name for log files")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--solver-binary", default=None,
                        help="Absolute path to live_solver binary "
                             "(default: $LIVE_SOLVER_BINARY → ../postflop-solver/target/release/examples/live_solver → ./target/release/examples/live_solver)")
    args = parser.parse_args()

    if not args.key:
        parser.error("Missing API key: pass --key or set RESEARCHER_API_KEY")

    log_path, api_jsonl, solver_jsonl = _allocate_log_paths(Path(args.log_dir), args.log_name)
    # Repurpose the third path slot (originally `_llm.jsonl` in the live-play
    # module) for our solver trace so all per-decision context lives next to
    # the API log.
    global _solver_log_path
    _solver_log_path = solver_jsonl.with_name(solver_jsonl.name.replace("_llm.jsonl", "_solver.jsonl"))

    # Wire the live-play module's API-response log too so /act responses get captured.
    live_play._json_log_path = api_jsonl

    _setup_logging(log_path)
    # _setup_logging only attaches handlers to the `gtowizard_live_play` logger;
    # mirror them onto ours so our log.info calls actually reach the file.
    for h in logging.getLogger("gtowizard_live_play").handlers:
        log.addHandler(h)
    log.setLevel(logging.DEBUG if args.debug else logging.INFO)
    log.info("API responses → %s", api_jsonl)
    log.info("Solver trace  → %s", _solver_log_path)

    binary = args.solver_binary or _autodetect_solver_binary()
    log.info("Launching LiveSolver subprocess (binary=%s) …", binary or "<LiveSolver default>")
    agent = LiveSolverAgent(sample=args.sample, seed=args.seed, binary=binary)

    stats = _Stats()
    headers = {"X-API-Key": args.key}
    session_start = datetime.now(timezone.utc)
    log.info("Session start (UTC): %s", session_start.isoformat(timespec="seconds"))

    try:
        with httpx.Client(base_url=args.url.rstrip("/"), headers=headers, timeout=180.0) as client:
            # Drain any leftovers from prior runs before starting fresh hands.
            _resume_open_hands(client, agent, stats)

            n_played = 0
            while True:
                if args.max_hands is not None and n_played >= args.max_hands:
                    log.info("max-hands=%d reached — stopping", args.max_hands)
                    break
                try:
                    _play_hand(client, agent, stats)
                    n_played += 1
                except KeyboardInterrupt:
                    raise
                except httpx.HTTPStatusError as exc:
                    code = exc.response.status_code
                    if code in (401, 403):
                        log.error("auth error %s — stopping", code)
                        break
                    log.error("HTTP %s (%r) — draining in-progress and continuing", code, exc)
                    try:
                        _resume_open_hands(client, agent, stats)
                    except Exception as drain_exc:
                        log.error("drain failed too (%r) — sleeping 30s and continuing", drain_exc)
                        time.sleep(30)
                    else:
                        time.sleep(5)
                except Exception as exc:
                    log.error("hand failed (%r) — draining in-progress and continuing", exc)
                    try:
                        _resume_open_hands(client, agent, stats)
                    except Exception as drain_exc:
                        log.error("drain failed too (%r) — sleeping 30s and continuing", drain_exc)
                        time.sleep(30)
                    else:
                        time.sleep(5)
    except KeyboardInterrupt:
        log.info("Interrupt received — shutting down.")
    finally:
        agent.close()

    n, bb_per_100, aivat_bb_per_100 = stats.final()
    log.info("=== Session final: hands=%d  bb/100=%+.2f  aivat_bb/100=%+.2f ===",
             n, bb_per_100, aivat_bb_per_100)


if __name__ == "__main__":
    main()
