"""Play many concurrent live hands against GTO Wizard AI, logging results continuously.

Each worker thread runs hands back-to-back. All threads share one model; GPU inference
is serialised via a lock so only one generate() runs at a time while HTTP calls happen
in parallel.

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
import torch
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt, wait_exponential
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = Path(__file__).resolve().parent
_API_SRC = _ROOT / "researcher-api-client" / "src"
if _API_SRC.is_dir():
    sys.path.insert(0, str(_API_SRC))

from models import ActRequest, GameServiceResponse  # noqa: E402
from prompt_formatter import format_prompt, parse_action_input  # noqa: E402
from utils import is_engine_busy_exception  # noqa: E402

_DEFAULT_API_URL = "https://researcher.gtowizard.com"
_GAME = "HUNL 200BB"
_SYSTEM_DIRECT = "You are an expert poker player. Respond with your action in <action></action> tags."
_COT_SUFFIX = (
    "\n\nReason explicitly about the spot before answering; produce your "
    "final move inside <action>...</action>."
)
_SYSTEM_COT = _SYSTEM_DIRECT + _COT_SUFFIX

# Selected at startup from --mode {direct,cot}; defaults to direct so existing
# launches preserve their behavior.
_SYSTEM = _SYSTEM_DIRECT

log = logging.getLogger("gtowizard_live_play")
_model_lock = threading.Lock()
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
    """Return `(text_log_path, api_jsonl_path, llm_jsonl_path)` for a fresh run.

    Creates `log_dir` if missing. Filenames embed today's date, current
    time-of-day, and a 1-indexed daily run counter so each invocation gets
    its own set of files. Layout:

        logs/<name>_<YYYYMMDD>_<HHMMSS>_run<N>.log
        logs/<name>_<YYYYMMDD>_<HHMMSS>_run<N>_api.jsonl
        logs/<name>_<YYYYMMDD>_<HHMMSS>_run<N>_llm.jsonl
    """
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
    """Running per-session counters. AIVAT is stored in bb units so both rate
    metrics emitted alongside each other (`bb/100` and `aivat_bb/100`) are
    directly comparable.
    """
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


def _fetch_and_log_results(
    client: httpx.Client,
    start_dt: datetime,
    *,
    tag: str = "results",
) -> None:
    """Fetch authoritative session stats from `GET /results` and log them.

    Window: `start_dt` (UTC, set when the session started) → now (UTC).
    Safe to call mid-run; failures are logged at WARNING and don't propagate.
    """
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
    """Fire-and-forget a `/results` poll after `_poll_delay` seconds.

    Each poll runs on its own daemon thread with its own short-lived httpx
    client, so workers never block on the propagation wait or the HTTP call.
    The handle is tracked in `_poll_threads` so `main()` can join at shutdown.
    """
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

def _extract_action_text(generated: str) -> str:
    # <action>raise 150</action>
    m = re.search(r"<action>\s*(.*?)\s*</action>", generated, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    # <raise> 15000 </raise>  →  "raise 15000"
    m = re.search(r"<(\w+)>\s*(.*?)\s*</\1>", generated, re.IGNORECASE | re.DOTALL)
    if m:
        tag, inner = m.group(1).strip(), m.group(2).strip()
        return f"{tag} {inner}" if inner else tag
    # <raise by 150>  (amount encoded in the tag name itself)
    m = re.search(r"<([^/>\s][^>]*)>", generated)
    if m:
        return m.group(1).strip()
    return generated.strip()


def _normalize_act(act: ActRequest, gs) -> tuple[ActRequest, str | None]:
    """Return (normalised action, error_message_or_None).

    Instead of raising or silently falling back, return an error string so the
    caller can feed it back to the model as a correction prompt.
    """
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


def _generate_once(
    model,
    tokenizer,
    messages: list[dict],
    *,
    max_new_tokens: int,
    temperature: float,
) -> tuple[str, float, float]:
    """Run one forward pass. Return (generated_text, t_wait_s, t_gen_s)."""
    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
    )
    if isinstance(inputs, torch.Tensor):
        inputs = {"input_ids": inputs}
    else:
        inputs = {k: v for k, v in inputs.items()}
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    do_sample = temperature > 0
    gen_kw: dict = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kw["temperature"] = temperature

    t0 = time.perf_counter()
    with _model_lock:
        t1 = time.perf_counter()
        with torch.inference_mode():
            outputs = model.generate(**gen_kw)
        t2 = time.perf_counter()

    input_len = inputs["input_ids"].shape[1]
    generated = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
    return generated, t1 - t0, t2 - t1


def _llm_act(
    model,
    tokenizer,
    gsr: GameServiceResponse,
    *,
    max_new_tokens: int,
    temperature: float,
    max_retries: int = 3,
) -> tuple[ActRequest, float, float]:
    """Return (action, total_t_lock_wait_s, total_t_generate_s)."""
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": format_prompt(gsr)},
    ]
    total_wait = total_gen = 0.0

    for attempt in range(max_retries):
        generated, t_wait, t_gen = _generate_once(
            model, tokenizer, messages,
            max_new_tokens=max_new_tokens, temperature=temperature,
        )
        total_wait += t_wait
        total_gen += t_gen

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
                "t_wait_s": t_wait,
                "t_gen_s": t_gen,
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
                "t_wait_s": t_wait,
                "t_gen_s": t_gen,
            })
            if error_msg is None:
                return act, total_wait, total_gen
            log.warning("attempt %d invalid action: %s — retrying with correction", attempt + 1, error_msg)

        # Append the model's bad reply and the correction, then retry
        messages.append({"role": "assistant", "content": generated})
        messages.append({"role": "user", "content": error_msg})

    # All retries exhausted — fall back to the safest legal action
    legal = set(gsr.game_state.legal_actions)
    fallback = next((a for a in ("k", "c", "f") if a in legal), sorted(legal)[0])
    log.error("all %d attempts failed — falling back to '%s'", max_retries, fallback)
    return ActRequest(action=fallback), total_wait, total_gen


# ── single hand ────────────────────────────────────────────────────────────────

def _finish_hand(
    client: httpx.Client,
    model,
    tokenizer,
    gsr: GameServiceResponse,
    stats: _Stats,
    *,
    max_new_tokens: int,
    temperature: float,
    label: str = "hand",
) -> None:
    """Play out an already-started hand to completion and record stats."""
    hand_t0 = time.perf_counter()
    hand_id = gsr.hand_id
    # API returns blinds as [BB, SB] (verified: HUNL 200BB → [100.0, 50.0],
    # starting_stack 20000 / 100 = 200BB).
    big_blind = gsr.game.blinds[0]

    steps = 0
    total_wait = total_gen = total_api = 0.0

    while not gsr.game_state.is_hand_over:
        steps += 1

        act, t_wait, t_gen = _llm_act(
            model, tokenizer, gsr, max_new_tokens=max_new_tokens, temperature=temperature
        )

        t = time.perf_counter()
        data = _post_json(client, f"/hands/{hand_id}/act", act.model_dump(exclude_none=True))
        t_api = time.perf_counter() - t
        _log_api_response(data)

        total_wait += t_wait
        total_gen += t_gen
        total_api += t_api

        log.debug(
            "  hand %d step %d | %s | wait=%4.2fs gen=%4.2fs api=%4.2fs",
            hand_id, steps, act.model_dump(exclude_none=True), t_wait, t_gen, t_api,
        )
        gsr = GameServiceResponse(**data)

    t_hand = time.perf_counter() - hand_t0
    gs = gsr.game_state
    winnings_bb = (gs.winnings or 0.0) / big_blind
    aivat_chips = gs.aivat_score or 0.0
    aivat_bb = aivat_chips / big_blind

    # Resumed hands belong to a prior session window — visible to the server's
    # /results report only under their original window — so exclude them from
    # this session's local stats to keep local/server reconcilable.
    if label == "resumed":
        log.info(
            "%s %7d | steps=%2d | win=%+7.2fbb | aivat=%+8.2fchips (%+7.2fbb)"
            "  ||  [not counted in session stats]"
            "  ||  gen=%.1fs wait=%.1fs api=%.1fs hand=%.1fs",
            label, hand_id, steps, winnings_bb, aivat_chips, aivat_bb,
            total_gen, total_wait, total_api, t_hand,
        )
        return

    n, bb_per_100, aivat_bb_per_100 = stats.record(winnings_bb, aivat_bb)

    log.info(
        "%s %7d | steps=%2d | win=%+7.2fbb | aivat=%+8.2fchips (%+7.2fbb)"
        "  ||  total=%d  bb/100=%+.2f  aivat_bb/100=%+.2f"
        "  ||  gen=%.1fs wait=%.1fs api=%.1fs hand=%.1fs",
        label, hand_id, steps, winnings_bb, aivat_chips, aivat_bb,
        n, bb_per_100, aivat_bb_per_100,
        total_gen, total_wait, total_api, t_hand,
    )

    if _session_start is not None and n % _results_poll_every == 0:
        _schedule_results_poll(_session_start, tag=f"results@n={n}")


def _play_hand(
    client: httpx.Client,
    model,
    tokenizer,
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
            client, model, tokenizer, gsr, stats,
            max_new_tokens=max_new_tokens, temperature=temperature,
        )
    finally:
        _mark_inactive(gsr.hand_id)


def _resume_in_progress(
    client: httpx.Client,
    model,
    tokenizer,
    stats: _Stats,
    *,
    max_new_tokens: int,
    temperature: float,
) -> None:
    """Finish any in-progress hands that aren't currently owned by an active worker.

    Safe to call mid-run: serialised by `_resume_lock`, and skips hand_ids that
    another worker is currently playing.
    """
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
                log.debug("hand %d game=%r != %r, skipping", gsr.hand_id, gsr.game.game_name, _GAME)
                continue
            if gsr.hand_id in active:
                log.debug("hand %d active in another worker, skipping resume", gsr.hand_id)
                continue
            if gsr.game_state.is_hand_over:
                log.debug("hand %d already finished, skipping", gsr.hand_id)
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
                    client, model, tokenizer, gsr, stats,
                    max_new_tokens=max_new_tokens, temperature=temperature,
                    label="resumed",
                )
            except Exception as exc:
                log.error("failed to resume hand %d: %r", gsr.hand_id, exc)
            finally:
                _mark_inactive(gsr.hand_id)


def _list_in_progress(client: httpx.Client) -> list[GameServiceResponse]:
    """Return parseable, still-open in-progress hands for `_GAME`."""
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
    """Force this hand to end ASAP via fold > check > call. No model calls.

    Does NOT touch stats — terminated hands are not the model's policy.
    """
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
    model,
    tokenizer,
    stats: _Stats,
    *,
    max_new_tokens: int,
    temperature: float,
    max_passes: int = 3,
) -> None:
    """Guarantee zero in-progress hands for `_GAME` before workers start.

    Pass 1: model-driven resume — any leftover hands get played out properly.
    Pass 2..N: force-terminate stragglers (fold/check/call), don't count in stats.
    Raises if hands remain after `max_passes` termination attempts.
    """
    log.info("Ensuring clean slate at startup …")

    initial = _list_in_progress(client)
    if initial:
        log.info("Found %d in-progress hand(s) — model-driven resume first", len(initial))
        _resume_in_progress(
            client, model, tokenizer, stats,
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
    model,
    tokenizer,
    game_name: str,
    stats: _Stats,
    stop: threading.Event,
    max_new_tokens: int,
    temperature: float,
    max_hands: int | None = None,
) -> None:
    headers = {"X-API-Key": api_key}
    with httpx.Client(base_url=base_url, headers=headers, timeout=180.0) as client:
        while not stop.is_set():
            if max_hands is not None and stats.hands >= max_hands:
                log.info("max-hands=%d reached — stopping worker", max_hands)
                stop.set()
                return
            try:
                _play_hand(
                    client, model, tokenizer, game_name, stats,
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

            # Recovery path for any handled error above: drain zombies, then back off.
            try:
                _resume_in_progress(
                    client, model, tokenizer, stats,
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
    parser.add_argument("--url", default=_DEFAULT_API_URL, help="API base URL")
    parser.add_argument("--model", default="YiPz/llama3-8b-pokerbench-sft",
                        help="Hugging Face model id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("direct", "cot"), default="direct",
                        help="System-prompt mode. direct (default) keeps the "
                             "original action-only system prompt; cot appends "
                             "a reasoning instruction matching the sft-mix-v1 "
                             "training distribution.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Hands in-flight simultaneously (default: 1). "
                             "The model is shared — GPU inference is always serialised. "
                             "Higher values hide API latency behind inference time.")
    parser.add_argument("--log-dir", default="logs",
                        help="Directory for run logs (default: logs/). Created if missing.")
    parser.add_argument("--log-name", default="HUNL200BB",
                        help="Base name for log files (default: HUNL200BB). "
                             "Each run writes a fresh "
                             "<name>_<YYYYMMDD>_<HHMMSS>_run<N>.log + matching _api.jsonl.")
    parser.add_argument("--debug", action="store_true",
                        help="Set log level to DEBUG (shows per-step timing and bet clamping)")
    parser.add_argument("--max-hands", type=int, default=None,
                        help="Stop after this many hands are recorded (default: run until Ctrl+C)")
    parser.add_argument("--poll-every", type=int, default=20,
                        help="Fetch /results every N completed hands (default: 20)")
    parser.add_argument("--poll-delay", type=float, default=5.0,
                        help="Seconds to wait before each /results poll "
                             "(server has propagation lag; default: 5.0). "
                             "Polls run on a background thread and never block workers.")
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
    torch.manual_seed(args.seed)

    global _SYSTEM
    _SYSTEM = _SYSTEM_COT if args.mode == "cot" else _SYSTEM_DIRECT
    log.info("system-prompt mode: %s", args.mode)

    log.info("Loading model %s …", args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    log.info(
        "Model loaded. Launching %d concurrent hands on game='%s'. Ctrl+C to stop.",
        args.concurrency, _GAME,
    )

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
    with httpx.Client(base_url=args.url.rstrip("/"), headers=headers, timeout=180.0) as client:
        _ensure_clean_slate(
            client, model, tokenizer, stats,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )

    worker_kw = dict(
        base_url=args.url.rstrip("/"),
        api_key=args.key,
        model=model,
        tokenizer=tokenizer,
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

    # Schedule the authoritative scoreboard poll and wait for any still-pending
    # background polls to land before exiting.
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
