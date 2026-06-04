"""Play many concurrent live hands against GTO Wizard AI, logging results continuously.

This variant queries an OpenAI-compatible chat completions endpoint
(e.g. a local vLLM / TGI server) instead of loading the model in-process.

    curl http://localhost:8000/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -d '{"model": "jevonmao/llama31-8b-gtow-lora",
           "messages": [{"role": "user", "content": "..."}],
           "max_tokens": 128}'

Each worker thread runs hands back-to-back. Model inference and HTTP calls
all run in parallel — there is no GPU lock since generation happens
server-side.

Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt, wait_exponential

_ROOT = Path(__file__).resolve().parent
_API_SRC = _ROOT / "researcher-api-client" / "src"
if _API_SRC.is_dir():
    sys.path.insert(0, str(_API_SRC))

from models import ActRequest, GameServiceResponse  # noqa: E402
from prompt_formatter import format_prompt, parse_action_input  # noqa: E402
from utils import is_engine_busy_exception  # noqa: E402

if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_DEFAULT_API_URL = "https://researcher.gtowizard.com"
_DEFAULT_LLM_URL = "http://localhost:8000/v1"
_GAME = "HUNL 200BB"
_SYSTEM = "You are an expert poker player. Respond with your action in <action></action> tags."
_SYSTEM_TOOLS = (
    "You are an expert poker player. Each decision includes a GTO SOLVER LOOKUP "
    "block with the game-theory-optimal action frequencies for the current spot. "
    "When its confidence is EXACT or APPROX, treat it as authoritative: choose the "
    "action with the highest frequency in hero_gto_strategy (or range_strategy if "
    "hero_gto_strategy is absent). APPROX means a texture-similar runout was "
    "substituted — still strong guidance. When confidence is LOW or MISS, rely on "
    "your own judgement. Respond with your action in <action></action> tags."
)

# Set in main() when --enable-tools is passed; read by `_llm_act`.
_gto_lookup = None  # type: ignore[var-annotated]

_STREET_PHRASE = {
    "preflop": "before the flop",
    "flop": "on the flop",
    "turn": "on the turn",
    "river": "on the river",
}


def _format_prompt_train_aligned(gsr: GameServiceResponse) -> str:
    """Wrap format_prompt to fix two known train/inference drifts.

    1. Prepend blind tokens (SB, BB) to action_history so format_prompt's
       preflop "first 2 tokens are blinds" assumption holds. Live API omits
       them, which on >=2-token preflop histories (3-bet pots) silently
       strips real actions from the narrative.

    2. Append the street suffix ("before the flop" / "on the flop" / ...)
       to the "Now it is your turn to make a move." line, matching what
       prepare_training_data.py post-processed into the training prompts.

    The 3rd known drift (post-action pot/stack in training data) cannot be
    fixed at inference without a retrain — see scratch_probe3.py.
    """
    bb = gsr.game.blinds[0]
    sb = gsr.game.blinds[1]
    sb_tok = f"b{int(sb)}" if sb == int(sb) else f"b{sb}"
    bb_tok = f"b{int(bb)}" if bb == int(bb) else f"b{bb}"

    orig_hist = list(gsr.game_state.action_history)
    already_has_blinds = (
        len(orig_hist) >= 2 and orig_hist[0] == sb_tok and orig_hist[1] == bb_tok
    )
    if not already_has_blinds:
        gsr.game_state.action_history = [sb_tok, bb_tok, *orig_hist]
    try:
        prompt = format_prompt(gsr)
    finally:
        if not already_has_blinds:
            gsr.game_state.action_history = orig_hist

    suffix = _STREET_PHRASE.get(gsr.game_state.street)
    if suffix:
        prompt = prompt.replace(
            "Now it is your turn to make a move.",
            f"Now it is your turn to make a move {suffix}.",
            1,
        )
    return prompt

log = logging.getLogger("gtowizard_live_play_api")
_resume_lock = threading.Lock()
_results_poll_every = 20
_session_start: datetime | None = None

# Background poll wiring — set once in main(), read by `_schedule_results_poll`
# so worker threads can fire-and-forget without juggling client/auth.
_poll_base_url: str | None = None
_poll_api_key: str | None = None
_poll_delay: float = 5.0
_poll_threads: list[threading.Thread] = []
_poll_threads_lock = threading.Lock()
_active_hand_ids: set[int] = set()
_active_hand_ids_lock = threading.Lock()


def _mark_active(hand_id: int) -> None:
    with _active_hand_ids_lock:
        _active_hand_ids.add(hand_id)


def _mark_inactive(hand_id: int) -> None:
    with _active_hand_ids_lock:
        _active_hand_ids.discard(hand_id)


def _snapshot_active() -> set[int]:
    with _active_hand_ids_lock:
        return set(_active_hand_ids)


# ── logging ────────────────────────────────────────────────────────────────────

def _allocate_log_paths(log_dir: Path, name: str) -> tuple[Path, Path, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    date_str = now.strftime("%Y%m%d")
    time_str = now.strftime("%H%M%S")
    existing = list(log_dir.glob(f"{name}_{date_str}_*_run*.log"))
    run_num = len(existing) + 1
    base = f"{name}_{date_str}_{time_str}_run{run_num}"
    return log_dir / f"{base}.log", log_dir / f"{base}_api.jsonl", log_dir / f"{base}_llm.jsonl"


def _setup_logging(log_path: Path) -> None:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-5s  %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    log.info("Logging to %s", log_path)


# ── stats ──────────────────────────────────────────────────────────────────────

@dataclass
class _Stats:
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    hands: int = 0
    bb_sum: float = 0.0
    aivat_bb_sum: float = 0.0

    def record(self, winnings_bb: float, aivat_bb: float) -> tuple[int, float, float]:
        with self._lock:
            self.hands += 1
            self.bb_sum += winnings_bb
            self.aivat_bb_sum += aivat_bb
            n = self.hands
            return n, self.bb_sum / n * 100, self.aivat_bb_sum / n * 100

    def final(self) -> tuple[int, float, float]:
        with self._lock:
            n = self.hands
            bb100 = self.bb_sum / n * 100 if n else 0.0
            aivat_bb_100 = self.aivat_bb_sum / n * 100 if n else 0.0
            return n, bb100, aivat_bb_100


# ── json history ──────────────────────────────────────────────────────────────

_json_log_path: Path | None = None
_json_log_lock = threading.Lock()

_llm_log_path: Path | None = None
_llm_log_lock = threading.Lock()


def _log_api_response(data: dict) -> None:
    if _json_log_path is None:
        return
    with _json_log_lock:
        with _json_log_path.open("a") as f:
            f.write(json.dumps(data) + "\n")


def _log_llm_trace(record: dict) -> None:
    if _llm_log_path is None:
        return
    with _llm_log_lock:
        with _llm_log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")


# ── http retry ─────────────────────────────────────────────────────────────────

def _log_retry(rs: RetryCallState) -> None:
    exc = rs.outcome.exception() if rs.outcome else None
    wait = rs.next_action.sleep if rs.next_action else 0.0
    log.warning("transient API error (%r), retrying in %.1fs …", exc, wait)


@retry(
    retry=retry_if_exception(is_engine_busy_exception),
    stop=stop_after_attempt(32),
    wait=wait_exponential(multiplier=2, min=2, max=32),
    before_sleep=_log_retry,
    reraise=True,
)
def _post_json(client: httpx.Client, path: str, payload: dict) -> dict:
    r = client.post(path, json=payload)
    if r.is_error:
        log.error("HTTP %s %s  payload=%s  response=%s", r.status_code, path, payload, r.text)
    r.raise_for_status()
    return r.json()


@retry(
    retry=retry_if_exception(is_engine_busy_exception),
    stop=stop_after_attempt(32),
    wait=wait_exponential(multiplier=2, min=2, max=32),
    before_sleep=_log_retry,
    reraise=True,
)
def _get_json(client: httpx.Client, path: str, params: dict | None = None) -> dict | list:
    r = client.get(path, params=params)
    if r.is_error:
        log.error("HTTP %s %s  params=%s  response=%s", r.status_code, path, params, r.text)
    r.raise_for_status()
    return r.json()


def _fetch_and_log_results(client: httpx.Client, start_dt: datetime, *, tag: str = "results") -> None:
    end_dt = datetime.now(timezone.utc)
    params = {
        "game_name": _GAME,
        "start_date": start_dt.strftime("%Y-%m-%dT%H:%M:%S"),
        "end_date": end_dt.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        data = _get_json(client, "/results", params=params)
    except Exception as exc:
        log.warning("/results fetch failed (%r)", exc)
        return
    if not isinstance(data, dict):
        log.warning("/results returned non-dict: %r", data)
        return
    log.info(
        "[%s] hands=%s  chips=%+.0f  bb/100=%+.2f  "
        "aivat_score=%+.0f  aivat_bb/100=%+.2f (±%.2f)  "
        "chance_corr_bb/100=%+.2f  action_corr_bb/100=%+.2f",
        tag,
        data.get("total_hands"),
        data.get("chips_won_loss", 0.0),
        data.get("bb_per_100", 0.0),
        data.get("aivat_score", 0.0),
        data.get("aivat_score_bb_per_100", 0.0),
        data.get("aivat_std_bb_per_100", 0.0),
        data.get("chance_correction_bb_per_100", 0.0),
        data.get("action_correction_bb_per_100", 0.0),
    )


def _schedule_results_poll(start_dt: datetime, tag: str) -> None:
    if _poll_base_url is None or _poll_api_key is None:
        log.debug("scheduled poll skipped (poll wiring not initialised)")
        return
    base_url = _poll_base_url
    api_key = _poll_api_key
    delay = _poll_delay

    def _run() -> None:
        time.sleep(delay)
        try:
            with httpx.Client(
                base_url=base_url,
                headers={"X-API-Key": api_key},
                timeout=60.0,
            ) as client:
                _fetch_and_log_results(client, start_dt, tag=tag)
        except Exception as exc:
            log.warning("scheduled poll [%s] failed (%r)", tag, exc)

    t = threading.Thread(target=_run, daemon=True, name=f"poll-{tag}")
    with _poll_threads_lock:
        _poll_threads.append(t)
    t.start()


# ── action helpers ─────────────────────────────────────────────────────────────

def _normalize_solver_token(text: str) -> str:
    """Rewrite GTO-solver action tokens into the form `parse_action_input` accepts.

    With --enable-tools the LLM often echoes the oracle's token verbatim
    (`bet_165`, `raise_to_495`, `allin_19375`); map those to `bet 165` etc.
    """
    t = text.strip()
    m = re.fullmatch(r"bet_(\d+)", t)
    if m:
        return f"bet {m.group(1)}"
    m = re.fullmatch(r"raise_to_(\d+)", t)
    if m:
        return f"raise {m.group(1)}"
    m = re.fullmatch(r"allin_(\d+)", t, re.IGNORECASE)
    if m:
        return "all in"
    return t


def _extract_action_text(generated: str) -> str:
    m = re.search(r"<action>\s*(.*?)\s*</action>", generated, re.IGNORECASE | re.DOTALL)
    if m:
        return _normalize_solver_token(m.group(1).strip())
    m = re.search(r"<(\w+)>\s*(.*?)\s*</\1>", generated, re.IGNORECASE | re.DOTALL)
    if m:
        tag, inner = m.group(1).strip(), m.group(2).strip()
        return _normalize_solver_token(f"{tag} {inner}" if inner else tag)
    m = re.search(r"<([^/>\s][^>]*)>", generated)
    if m:
        return _normalize_solver_token(m.group(1).strip())
    return _normalize_solver_token(generated.strip())


def _normalize_act(act: ActRequest, gs) -> tuple[ActRequest, str | None]:
    legal = set(gs.legal_actions)
    if act.action not in legal:
        _LEGAL_NAMES = {"k": "check", "c": "call", "f": "fold", "b": "bet/raise"}
        legal_english = [_LEGAL_NAMES[a] for a in ("k", "c", "f", "b") if a in legal]
        return act, (
            f"Invalid action '{act.action}'. "
            f"Legal actions are: {', '.join(legal_english)}. Choose one of these."
        )
    if act.action == "b":
        rng = gs.raise_range
        if rng is None:
            return act, "Bet is not available right now (no raise range). Choose check, call, or fold."
        lo, hi = int(rng.min), int(rng.max)
        hero = next((p for p in gs.players if p.hole_cards is not None), None)
        if hero is not None:
            hi = min(hi, int(hero.stack))
        amt = int(act.amount) if act.amount is not None else lo
        clamped = max(lo, min(hi, amt))
        if clamped != amt:
            return ActRequest(action="b", amount=clamped), (
                f"Bet amount {amt} is outside the allowed range. "
                f"You must bet between {lo} and {hi} chips "
                f"(your stack is {int(hero.stack) if hero else '?'} chips). "
                f"Please choose an amount between {lo} and {hi}."
            )
        return ActRequest(action="b", amount=clamped), None
    return act, None


# ── LLM HTTP call ──────────────────────────────────────────────────────────────

def _is_llm_transient(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (408, 429, 500, 502, 503, 504)
    if isinstance(exc, (httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout,
                        httpx.RemoteProtocolError, httpx.PoolTimeout)):
        return True
    return False


@retry(
    retry=retry_if_exception(_is_llm_transient),
    stop=stop_after_attempt(8),
    wait=wait_exponential(multiplier=2, min=2, max=32),
    before_sleep=_log_retry,
    reraise=True,
)
def _chat_completion(
    client: httpx.Client,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float,
) -> tuple[str, float]:
    """POST /chat/completions. Return (content_text, t_request_s)."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    t0 = time.perf_counter()
    r = client.post("/chat/completions", json=payload)
    if r.is_error:
        log.error("LLM HTTP %s  response=%s", r.status_code, r.text)
    r.raise_for_status()
    elapsed = time.perf_counter() - t0
    data = r.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected chat completion response: {data!r}") from exc
    return content or "", elapsed


def _gto_oracle_section(gsr: GameServiceResponse) -> str:
    """Build the GTO-solver lookup block appended to the LLM prompt.

    Always-call: the agent queries the solve database for the current node
    and hands the LLM the result. Returns '' if tools are disabled or no
    hero is present; a degraded note if the lookup itself fails.
    """
    if _gto_lookup is None:
        return ""
    from gto_lookup import actions as _A  # local import: optional dependency

    gs = gsr.game_state
    hero = next((p for p in gs.players if p.hole_cards is not None), None)
    if hero is None or hero.hole_cards is None:
        return ""
    hole = [hero.hole_cards[i:i + 2] for i in range(0, len(hero.hole_cards), 2)]
    board_str = gs.board_cards or ""
    board = [board_str[i:i + 2] for i in range(0, len(board_str), 2)]
    raw_history = list(gs.action_history)

    matchup = ""
    if len(board) >= 3:
        try:
            matchup = _A.derive_matchup(_A.split_streets(raw_history)[0])
        except Exception:
            matchup = ""  # limped/all-in preflop etc. -> query will MISS

    try:
        result = _gto_lookup.query(matchup, board, raw_history, hole)
        payload = json.dumps(result.to_tool_json(), separators=(",", ":"))
    except Exception as exc:  # never let a lookup error abort the hand
        return f"GTO SOLVER LOOKUP: unavailable ({exc!r}). Use your own judgement."

    return (
        "GTO SOLVER LOOKUP (optimal reference for this exact spot):\n"
        + payload
        + "\nPick the highest-frequency action for your hand unless confidence "
          "is LOW or MISS."
    )


def _llm_act(
    llm_client: httpx.Client,
    model: str,
    gsr: GameServiceResponse,
    *,
    max_new_tokens: int,
    temperature: float,
    max_retries: int = 3,
) -> tuple[ActRequest, float]:
    """Return (action, total_llm_request_s).

    When `--enable-tools` set `_gto_lookup`, a GTO oracle block is appended to
    the user prompt and the tool-aware system prompt is used.
    """
    system_prompt = _SYSTEM
    user_content = _format_prompt_train_aligned(gsr)
    if _gto_lookup is not None:
        oracle = _gto_oracle_section(gsr)
        if oracle:
            user_content = f"{user_content}\n\n{oracle}"
            system_prompt = _SYSTEM_TOOLS

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    total_llm = 0.0

    for attempt in range(max_retries):
        generated, t_llm = _chat_completion(
            llm_client, model, messages,
            max_tokens=max_new_tokens, temperature=temperature,
        )
        total_llm += t_llm

        action_text = _extract_action_text(generated)
        try:
            act = parse_action_input(action_text, gsr)
        except ValueError as parse_err:
            error_msg = (
                f"Could not understand '{action_text}'. "
                "Reply with exactly one of: check, call, fold, or bet <amount>."
            )
            log.warning("attempt %d parse error: %s — retrying with correction", attempt + 1, parse_err)
            _log_llm_trace({
                "hand_id": gsr.hand_id,
                "street": gsr.game_state.street,
                "attempt": attempt + 1,
                "messages": messages,
                "raw_output": generated,
                "action_text": action_text,
                "outcome": "parse_error",
                "error": str(parse_err),
                "t_llm_s": t_llm,
            })
        else:
            act, error_msg = _normalize_act(act, gsr.game_state)
            _log_llm_trace({
                "hand_id": gsr.hand_id,
                "street": gsr.game_state.street,
                "attempt": attempt + 1,
                "messages": messages,
                "raw_output": generated,
                "action_text": action_text,
                "parsed_action": act.model_dump(exclude_none=True),
                "outcome": "ok" if error_msg is None else "invalid_action",
                "error": error_msg,
                "t_llm_s": t_llm,
            })
            if error_msg is None:
                return act, total_llm
            log.warning("attempt %d invalid action: %s — retrying with correction", attempt + 1, error_msg)

        messages.append({"role": "assistant", "content": generated})
        messages.append({"role": "user", "content": error_msg})

    legal = set(gsr.game_state.legal_actions)
    fallback = next((a for a in ("k", "c", "f") if a in legal), sorted(legal)[0])
    log.error("all %d attempts failed — falling back to '%s'", max_retries, fallback)
    return ActRequest(action=fallback), total_llm


# ── single hand ────────────────────────────────────────────────────────────────

def _finish_hand(
    client: httpx.Client,
    llm_client: httpx.Client,
    model: str,
    gsr: GameServiceResponse,
    stats: _Stats,
    *,
    max_new_tokens: int,
    temperature: float,
    label: str = "hand",
) -> None:
    hand_t0 = time.perf_counter()
    hand_id = gsr.hand_id
    big_blind = gsr.game.blinds[0]

    steps = 0
    total_llm = total_api = 0.0

    while not gsr.game_state.is_hand_over:
        steps += 1

        act, t_llm = _llm_act(
            llm_client, model, gsr,
            max_new_tokens=max_new_tokens, temperature=temperature,
        )

        t = time.perf_counter()
        data = _post_json(client, f"/hands/{hand_id}/act", act.model_dump(exclude_none=True))
        t_api = time.perf_counter() - t
        _log_api_response(data)

        total_llm += t_llm
        total_api += t_api

        log.debug(
            "  hand %d step %d | %s | llm=%4.2fs api=%4.2fs",
            hand_id, steps, act.model_dump(exclude_none=True), t_llm, t_api,
        )
        gsr = GameServiceResponse(**data)

    t_hand = time.perf_counter() - hand_t0
    gs = gsr.game_state
    winnings_bb = (gs.winnings or 0.0) / big_blind
    aivat_chips = gs.aivat_score or 0.0
    aivat_bb = aivat_chips / big_blind

    if label == "resumed":
        log.info(
            "%s %7d | steps=%2d | win=%+7.2fbb | aivat=%+8.2fchips (%+7.2fbb)"
            "  ||  [not counted in session stats]"
            "  ||  llm=%.1fs api=%.1fs hand=%.1fs",
            label, hand_id, steps, winnings_bb, aivat_chips, aivat_bb,
            total_llm, total_api, t_hand,
        )
        return

    n, bb_per_100, aivat_bb_per_100 = stats.record(winnings_bb, aivat_bb)

    log.info(
        "%s %7d | steps=%2d | win=%+7.2fbb | aivat=%+8.2fchips (%+7.2fbb)"
        "  ||  total=%d  bb/100=%+.2f  aivat_bb/100=%+.2f"
        "  ||  llm=%.1fs api=%.1fs hand=%.1fs",
        label, hand_id, steps, winnings_bb, aivat_chips, aivat_bb,
        n, bb_per_100, aivat_bb_per_100,
        total_llm, total_api, t_hand,
    )

    if _session_start is not None and n % _results_poll_every == 0:
        _schedule_results_poll(_session_start, tag=f"results@n={n}")


def _play_hand(
    client: httpx.Client,
    llm_client: httpx.Client,
    model: str,
    game_name: str,
    stats: _Stats,
    *,
    max_new_tokens: int,
    temperature: float,
) -> None:
    t = time.perf_counter()
    data = _post_json(client, "/hands", {"game_name": game_name})
    log.debug("hand create=%.2fs", time.perf_counter() - t)
    _log_api_response(data)
    gsr = GameServiceResponse(**data)
    _mark_active(gsr.hand_id)
    try:
        _finish_hand(
            client, llm_client, model, gsr, stats,
            max_new_tokens=max_new_tokens, temperature=temperature,
        )
    finally:
        _mark_inactive(gsr.hand_id)


def _resume_in_progress(
    client: httpx.Client,
    llm_client: httpx.Client,
    model: str,
    stats: _Stats,
    *,
    max_new_tokens: int,
    temperature: float,
) -> None:
    with _resume_lock:
        raw = _get_json(client, "/hands/in-progress", params={"game_name": _GAME})
        if not isinstance(raw, list):
            log.error("/hands/in-progress returned non-list: %r", raw)
            return

        active = _snapshot_active()
        candidates: list[GameServiceResponse] = []
        for h in raw:
            _log_api_response(h)
            try:
                gsr = GameServiceResponse(**h)
            except Exception as exc:
                log.warning("could not parse in-progress hand JSON (%r), skipping", exc)
                continue
            if gsr.game.game_name != _GAME:
                continue
            if gsr.hand_id in active:
                continue
            if gsr.game_state.is_hand_over:
                continue
            candidates.append(gsr)

        if not candidates:
            log.info("No in-progress hands to resume.")
            return
        log.info("Resuming %d in-progress hand(s) …", len(candidates))
        for gsr in candidates:
            _mark_active(gsr.hand_id)
            try:
                _finish_hand(
                    client, llm_client, model, gsr, stats,
                    max_new_tokens=max_new_tokens, temperature=temperature,
                    label="resumed",
                )
            except Exception as exc:
                log.error("failed to resume hand %d: %r", gsr.hand_id, exc)
            finally:
                _mark_inactive(gsr.hand_id)


def _list_in_progress(client: httpx.Client) -> list[GameServiceResponse]:
    raw = _get_json(client, "/hands/in-progress", params={"game_name": _GAME})
    if not isinstance(raw, list):
        log.error("/hands/in-progress returned non-list: %r", raw)
        return []
    out: list[GameServiceResponse] = []
    for h in raw:
        try:
            gsr = GameServiceResponse(**h)
        except Exception as exc:
            log.warning("could not parse in-progress hand JSON (%r), skipping", exc)
            continue
        if gsr.game.game_name != _GAME:
            continue
        if gsr.game_state.is_hand_over:
            continue
        out.append(gsr)
    return out


def _terminate_hand(client: httpx.Client, gsr: GameServiceResponse) -> None:
    hand_id = gsr.hand_id
    steps = 0
    while not gsr.game_state.is_hand_over:
        legal = set(gsr.game_state.legal_actions)
        action = next((a for a in ("f", "k", "c") if a in legal), None)
        if action is None:
            raise RuntimeError(
                f"hand {hand_id}: no fold/check/call available (legal={sorted(legal)})"
            )
        data = _post_json(
            client, f"/hands/{hand_id}/act", ActRequest(action=action).model_dump(exclude_none=True)
        )
        _log_api_response(data)
        gsr = GameServiceResponse(**data)
        steps += 1
    log.info("terminated hand %d in %d step(s) (forced fold/check/call)", hand_id, steps)


def _ensure_clean_slate(
    client: httpx.Client,
    llm_client: httpx.Client,
    model: str,
    stats: _Stats,
    *,
    max_new_tokens: int,
    temperature: float,
    max_passes: int = 3,
) -> None:
    log.info("Ensuring clean slate at startup …")

    initial = _list_in_progress(client)
    if initial:
        log.info("Found %d in-progress hand(s) — model-driven resume first", len(initial))
        _resume_in_progress(
            client, llm_client, model, stats,
            max_new_tokens=max_new_tokens, temperature=temperature,
        )

    for pass_idx in range(1, max_passes + 1):
        stragglers = _list_in_progress(client)
        if not stragglers:
            log.info("Clean slate verified: 0 in-progress hands for game=%r", _GAME)
            return
        log.warning(
            "Pass %d: %d straggler(s) remain (%s) — force-terminating",
            pass_idx, len(stragglers), [g.hand_id for g in stragglers],
        )
        for gsr in stragglers:
            try:
                _terminate_hand(client, gsr)
            except Exception as exc:
                log.error("force-terminate failed for hand %d: %r", gsr.hand_id, exc)

    remaining = _list_in_progress(client)
    if remaining:
        raise RuntimeError(
            f"Could not achieve clean slate: {len(remaining)} hand(s) still in-progress "
            f"for game={_GAME!r} after {max_passes} termination passes: "
            f"{[g.hand_id for g in remaining]}"
        )
    log.info("Clean slate verified after termination.")


# ── worker loop ────────────────────────────────────────────────────────────────

def _worker(
    base_url: str,
    api_key: str,
    llm_url: str,
    llm_api_key: str | None,
    model: str,
    game_name: str,
    stats: _Stats,
    stop: threading.Event,
    max_new_tokens: int,
    temperature: float,
    max_hands: int | None = None,
) -> None:
    headers = {"X-API-Key": api_key}
    llm_headers = {"Content-Type": "application/json"}
    if llm_api_key:
        llm_headers["Authorization"] = f"Bearer {llm_api_key}"
    with httpx.Client(base_url=base_url, headers=headers, timeout=180.0) as client, \
         httpx.Client(base_url=llm_url, headers=llm_headers, timeout=300.0) as llm_client:
        while not stop.is_set():
            if max_hands is not None and stats.hands >= max_hands:
                log.info("max-hands=%d reached — stopping worker", max_hands)
                stop.set()
                return
            try:
                _play_hand(
                    client, llm_client, model, game_name, stats,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
                continue
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                if code in (401, 403):
                    log.error("auth error %s — stopping worker", code)
                    return
                if code == 409:
                    log.warning("409 conflict — cleaning up in-progress hands")
                else:
                    log.error("HTTP %s (%r) — cleaning up in-progress hands", code, exc)
            except Exception as exc:
                if stop.is_set():
                    return
                log.error("hand failed (%r) — cleaning up in-progress hands", exc)

            try:
                _resume_in_progress(
                    client, llm_client, model, stats,
                    max_new_tokens=max_new_tokens, temperature=temperature,
                )
            except Exception as resume_exc:
                log.error("resume failed (%r)", resume_exc)
            if not stop.is_set():
                time.sleep(5)


# ── entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", default=os.environ.get("RESEARCHER_API_KEY"),
                        help="Researcher API key (default: env RESEARCHER_API_KEY)")
    parser.add_argument("--url", default=_DEFAULT_API_URL, help="GTOWizard API base URL")
    parser.add_argument("--llm-url", default=_DEFAULT_LLM_URL,
                        help="OpenAI-compatible chat completions base URL "
                             f"(default: {_DEFAULT_LLM_URL})")
    parser.add_argument("--llm-key", default=os.environ.get("OPENAI_API_KEY"),
                        help="Bearer token for LLM server (default: env OPENAI_API_KEY, "
                             "optional for local servers)")
    parser.add_argument("--model", default="jevonmao/llama31-8b-gtow-lora",
                        help="Model id passed to the LLM server")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Hands in-flight simultaneously (default: 1). "
                             "The LLM server handles batching; raise this to saturate it.")
    parser.add_argument("--log-dir", default="logs",
                        help="Directory for run logs (default: logs/).")
    parser.add_argument("--log-name", default="HUNL200BB_api",
                        help="Base name for log files (default: HUNL200BB_api).")
    parser.add_argument("--debug", action="store_true",
                        help="Set log level to DEBUG")
    parser.add_argument("--max-hands", type=int, default=None,
                        help="Stop after this many hands are recorded (default: run until Ctrl+C)")
    parser.add_argument("--poll-every", type=int, default=20,
                        help="Fetch /results every N completed hands (default: 20)")
    parser.add_argument("--poll-delay", type=float, default=5.0,
                        help="Seconds to wait before each /results poll (default: 5.0)")
    parser.add_argument("--enable-tools", action="store_true",
                        help="Append a GTO solver lookup to every decision prompt "
                             "(reads the solve DB at --gto-lookup-root).")
    parser.add_argument("--gto-lookup-root", default="/home/jevon/solves_combo",
                        help="Root dir of the GTO solve database (default: "
                             "/home/jevon/solves_combo).")
    args = parser.parse_args()

    if not args.key:
        parser.error("Missing API key: pass --key or set RESEARCHER_API_KEY")

    global _json_log_path, _llm_log_path
    log_path, _json_log_path, _llm_log_path = _allocate_log_paths(Path(args.log_dir), args.log_name)

    _setup_logging(log_path)
    log.info("API response history → %s", _json_log_path)
    log.info("LLM trace log       → %s", _llm_log_path)
    if args.debug:
        log.setLevel(logging.DEBUG)

    llm_url = args.llm_url.rstrip("/")
    log.info("LLM endpoint: %s  model=%s", llm_url, args.model)

    # Sanity-check that the LLM server is reachable before launching workers.
    llm_headers = {"Content-Type": "application/json"}
    if args.llm_key:
        llm_headers["Authorization"] = f"Bearer {args.llm_key}"
    try:
        with httpx.Client(base_url=llm_url, headers=llm_headers, timeout=30.0) as probe:
            content, t_probe = _chat_completion(
                probe, args.model,
                [{"role": "user", "content": "ping"}],
                max_tokens=4, temperature=0.0,
            )
        log.info("LLM probe ok (%.2fs): %r", t_probe, content[:80])
    except Exception as exc:
        log.error("LLM probe failed at %s: %r", llm_url, exc)
        sys.exit(1)

    if args.enable_tools:
        global _gto_lookup
        from gto_lookup.lookup import GtoLookup
        log.info("Loading GTO solve index from %s …", args.gto_lookup_root)
        _gto_lookup = GtoLookup(args.gto_lookup_root)
        log.info("GTO lookup enabled (%d solve files indexed).", len(_gto_lookup.index))

    log.info("Launching %d concurrent hands on game='%s'. Ctrl+C to stop.",
             args.concurrency, _GAME)

    stats = _Stats()
    stop = threading.Event()

    global _session_start, _results_poll_every
    global _poll_base_url, _poll_api_key, _poll_delay
    _session_start = datetime.now(timezone.utc)
    _results_poll_every = max(1, args.poll_every)
    _poll_base_url = args.url.rstrip("/")
    _poll_api_key = args.key
    _poll_delay = max(0.0, args.poll_delay)
    log.info("Session start (UTC): %s", _session_start.isoformat(timespec="seconds"))

    headers = {"X-API-Key": args.key}
    with httpx.Client(base_url=args.url.rstrip("/"), headers=headers, timeout=180.0) as client, \
         httpx.Client(base_url=llm_url, headers=llm_headers, timeout=300.0) as llm_client:
        _ensure_clean_slate(
            client, llm_client, args.model, stats,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

    worker_kw = dict(
        base_url=args.url.rstrip("/"),
        api_key=args.key,
        llm_url=llm_url,
        llm_api_key=args.llm_key,
        model=args.model,
        game_name=_GAME,
        stats=stats,
        stop=stop,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        max_hands=args.max_hands,
    )
    threads = [
        threading.Thread(target=_worker, kwargs=worker_kw, daemon=True)
        for _ in range(args.concurrency)
    ]
    for t in threads:
        t.start()

    try:
        while not stop.is_set() and any(t.is_alive() for t in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Interrupt received — finishing in-progress hands …")
        stop.set()
    for t in threads:
        t.join()

    n, bb_per_100, aivat_bb_per_100 = stats.final()
    log.info(
        "=== Session final (client-side): hands=%d  bb/100=%+.2f  aivat_bb/100=%+.2f ===",
        n, bb_per_100, aivat_bb_per_100,
    )

    _schedule_results_poll(_session_start, tag="results@final")
    with _poll_threads_lock:
        pending = list(_poll_threads)
    if pending:
        log.info("Waiting up to %.0fs for %d scheduled /results poll(s) to complete …",
                 _poll_delay + 60, len(pending))
        for t in pending:
            t.join(timeout=_poll_delay + 60)


if __name__ == "__main__":
    main()
