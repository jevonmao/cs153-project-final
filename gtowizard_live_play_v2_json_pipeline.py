"""V2 pipeline: feed raw GameServiceResponse JSON to the model; expect JSON back.

Differences from gtowizard_live_play_local_model.py (v1):
  - System prompt is the verbatim research-experiment specification (below).
  - User prompt is the raw GameServiceResponse JSON — no NL narrative, no
    field reshaping.
  - Model must respond with one JSON object: {"reasoning", "action", "amount"?}.

This is a research-experiment harness. Malformed responses, illegal actions,
and unexpected errors are logged loudly with full context. There is NO
safest-action fallback: after `max_retries` failed correction attempts on a
single decision, the run halts so the failure is visible immediately.

Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import httpx
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_ROOT = Path(__file__).resolve().parent
_API_SRC = _ROOT / "researcher-api-client" / "src"
if _API_SRC.is_dir():
    sys.path.insert(0, str(_API_SRC))

# Reuse only small, pure helpers from v1; v2 owns its own orchestration so v1
# stays untouched.
from gtowizard_live_play_local_model import _Stats, _generate_once, _normalize_act, _post_json  # noqa: E402

from models import ActRequest, GameServiceResponse  # noqa: E402

_DEFAULT_API_URL = "https://researcher.gtowizard.com"
_GAME = "HUNL 200BB"

_V2_SYSTEM = """You are an expert poker player playing heads-up No-Limit Texas Hold'em. Your sole objective is to maximize your expected value against GTO Wizard, an AI solver trying to approximate a Nash Equilibrium.

Game State Information: You will receive comprehensive game state data including:
- hand_id: Unique identifier for the current hand
- game: Game configuration (blinds, starting stack, format)
- game_state: Current decision point with the following fields:
  - street: Current betting round ("preflop", "flop", "turn", or "river")
  - board_cards: Community cards (empty string on preflop, e.g., "AhKd3c" on flop)
  - common_pot: Chips in the middle from completed betting rounds
  - total_pot: Total chips committed (common_pot + current round bets)
  - players: List of two players with:
    * name: Player identifier
    * position: "BB" (Big Blind) or "SB" (Small Blind)
    * stack: Remaining chips
    * hole_cards: Your private cards (visible only for you, null for opponent)
  - legal_actions: Base actions you can take (subset of ["f", "c", "k", "b"])
  - raise_range: If "b" is legal, the min/max chip amounts for betting/raising
  - action_history: Complete sequence of actions in this hand (see format below)
  - is_hand_over: Whether the hand has concluded
  - has_gto_wizard_folded: Whether your opponent has folded
  - winnings: Your chips won/lost (relevant when hand is over)

Response Format: You must respond with a JSON object containing:
- reasoning: A brief 1-2 sentence explanation of your strategic thinking for this play
- action: One of the legal_actions ("f", "k", "c", or "b")
- amount: Required only for "b" action, must be within raise_range.min and raise_range.max

Action History Format: The action_history shows all actions sequentially from the start of the hand:
- 'f': Player folded
- 'c': Player called the current bet
- 'k': Player checked
- 'bX': Player bet/raised to X total chips in this betting round
- '_': Betting round ended (separator between preflop/flop/turn/river)

Example action_history: ['b200', 'b800', 'c', '_', 'k', 'b1600', 'c', '_', 'k']
- Preflop: SB bet 200, BB raised to 800, SB called
- Flop: BB checked, SB bet 1600, BB called
- Turn: Both players checked
- River: Both players checked

Important Notes:
- You are always one of the two players; never GTO Wizard."""

log = logging.getLogger("gtowizard_live_play_v2")


class LLMResponseError(RuntimeError):
    """LLM produced invalid responses on every correction attempt for one decision."""


# ── logging ────────────────────────────────────────────────────────────────────

def _setup_logging(log_path: Path) -> None:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-5s  %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(sh)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    log.addHandler(fh)
    log.info("Logging to %s", log_path)


# ── json-history sidecar ──────────────────────────────────────────────────────

_json_log_path: Path | None = None
_json_log_lock = threading.Lock()


def _log_api_response(data: dict) -> None:
    if _json_log_path is None:
        return
    with _json_log_lock:
        with _json_log_path.open("a") as f:
            f.write(json.dumps(data) + "\n")


# ── response parsing ──────────────────────────────────────────────────────────

def _extract_json_object(text: str) -> str:
    """Return the first balanced {...} block in text, ignoring ``` fences.

    Raises ValueError if no balanced object is found.
    """
    stripped = text.strip()
    for fence in ("```json", "```JSON", "```"):
        if stripped.startswith(fence):
            stripped = stripped[len(fence):].lstrip()
            break
    if stripped.endswith("```"):
        stripped = stripped[:-3].rstrip()

    start = stripped.find("{")
    if start == -1:
        raise ValueError("no '{' found")
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(stripped)):
        ch = stripped[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return stripped[start:i + 1]
    raise ValueError("unbalanced braces")


def _parse_json_response(text: str) -> tuple[ActRequest | None, str | None]:
    """Parse model output.

    Returns (act_or_None, error_msg_or_None). Exactly one is non-None.
    Never raises — malformed input becomes a correction message.
    """
    try:
        block = _extract_json_object(text)
    except ValueError as exc:
        return None, (
            f"Could not find a JSON object in your response ({exc}). "
            "Reply with exactly one JSON object containing keys "
            "'reasoning', 'action', and (if action is 'b') 'amount'."
        )
    try:
        obj = json.loads(block)
    except json.JSONDecodeError as exc:
        return None, (
            f"Response was not valid JSON ({exc}). "
            "Reply with exactly one JSON object containing keys "
            "'reasoning', 'action', and (if action is 'b') 'amount'."
        )
    if not isinstance(obj, dict):
        return None, "Top-level response must be a JSON object, not an array or scalar."

    action = obj.get("action")
    if not isinstance(action, str) or action not in {"f", "c", "k", "b"}:
        return None, (
            f"Invalid 'action' field: {action!r}. Must be one of 'f', 'c', 'k', or 'b'."
        )
    if action == "b":
        amount = obj.get("amount")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            return None, (
                f"'action' is 'b' but 'amount' is missing or not a number (got {amount!r}). "
                "Provide an integer chip amount in the 'amount' field."
            )
        return ActRequest(action="b", amount=int(amount)), None
    return ActRequest(action=action), None


# ── LLM decision ──────────────────────────────────────────────────────────────

def _serialize_gsr(gsr: GameServiceResponse) -> str:
    return json.dumps(gsr.model_dump(mode="json"), indent=2)


def _llm_act_v2(
    model,
    tokenizer,
    gsr: GameServiceResponse,
    *,
    max_new_tokens: int,
    temperature: float,
    max_retries: int = 3,
) -> tuple[ActRequest, float, float]:
    """Return (action, total_lock_wait_s, total_generate_s).

    Raises LLMResponseError after max_retries failed attempts. Every attempt's
    full raw output is logged at DEBUG; failed attempts are also logged at
    WARNING with the raw text and the error fed back to the model.
    """
    messages = [
        {"role": "system", "content": _V2_SYSTEM},
        {"role": "user", "content": _serialize_gsr(gsr)},
    ]
    total_wait = total_gen = 0.0
    attempts: list[tuple[int, str, str]] = []  # (n, raw, error)

    for attempt in range(max_retries):
        generated, t_wait, t_gen = _generate_once(
            model, tokenizer, messages,
            max_new_tokens=max_new_tokens, temperature=temperature,
        )
        total_wait += t_wait
        total_gen += t_gen
        log.debug("hand %d attempt %d raw=%r", gsr.hand_id, attempt + 1, generated)

        act, error_msg = _parse_json_response(generated)
        if error_msg is None:
            assert act is not None
            act, error_msg = _normalize_act(act, gsr.game_state)
            if error_msg is None:
                return act, total_wait, total_gen

        attempts.append((attempt + 1, generated, error_msg))
        log.warning(
            "hand %d attempt %d invalid: %s\n  raw=%r",
            gsr.hand_id, attempt + 1, error_msg, generated,
        )
        messages.append({"role": "assistant", "content": generated})
        messages.append({"role": "user", "content": error_msg})

    detail = "\n".join(
        f"  attempt {n}: error={err!r}\n    raw={raw!r}" for n, raw, err in attempts
    )
    raise LLMResponseError(
        f"hand {gsr.hand_id}: {max_retries} consecutive invalid LLM responses.\n{detail}"
    )


# ── hand play ─────────────────────────────────────────────────────────────────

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
    hand_t0 = time.perf_counter()
    hand_id = gsr.hand_id
    big_blind = gsr.game.blinds[1]
    steps = 0
    total_wait = total_gen = total_api = 0.0

    while not gsr.game_state.is_hand_over:
        steps += 1
        act, t_wait, t_gen = _llm_act_v2(
            model, tokenizer, gsr,
            max_new_tokens=max_new_tokens, temperature=temperature,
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
    aivat = gs.aivat_score or 0.0
    n, bb100, aivat_avg = stats.record(winnings_bb, aivat)
    log.info(
        "%s %7d | steps=%2d | win=%+7.1fbb | aivat=%+7.2f"
        "  ||  total=%d  bb/100=%+.2f  aivat_avg=%+.3f"
        "  ||  gen=%.1fs wait=%.1fs api=%.1fs hand=%.1fs",
        label, hand_id, steps, winnings_bb, aivat, n, bb100, aivat_avg,
        total_gen, total_wait, total_api, t_hand,
    )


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
    _finish_hand(
        client, model, tokenizer, gsr, stats,
        max_new_tokens=max_new_tokens, temperature=temperature,
    )


def _resume_in_progress(
    client: httpx.Client,
    model,
    tokenizer,
    stats: _Stats,
    *,
    max_new_tokens: int,
    temperature: float,
) -> None:
    resp = client.get("/hands/in-progress", params={"game_name": _GAME})
    resp.raise_for_status()
    raw_hands = resp.json()
    for h in raw_hands:
        _log_api_response(h)
    hands = [GameServiceResponse(**h) for h in raw_hands]
    if not hands:
        log.info("No in-progress hands found.")
        return
    log.info("Resuming %d in-progress hand(s) …", len(hands))
    for gsr in hands:
        if gsr.game_state.is_hand_over:
            continue
        _finish_hand(
            client, model, tokenizer, gsr, stats,
            max_new_tokens=max_new_tokens, temperature=temperature, label="resumed",
        )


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
) -> None:
    headers = {"X-API-Key": api_key}
    with httpx.Client(base_url=base_url, headers=headers, timeout=180.0) as client:
        while not stop.is_set():
            try:
                _play_hand(
                    client, model, tokenizer, game_name, stats,
                    max_new_tokens=max_new_tokens, temperature=temperature,
                )
            except LLMResponseError as exc:
                log.error("HALT — LLM response error:\n%s", exc)
                stop.set()
                return
            except httpx.HTTPStatusError as exc:
                body = exc.response.text if exc.response is not None else "<no body>"
                log.error(
                    "HALT — HTTP %s on %s: %s",
                    exc.response.status_code if exc.response is not None else "?",
                    exc.request.url if exc.request is not None else "?",
                    body,
                )
                stop.set()
                return
            except Exception:
                log.exception("HALT — unexpected error")
                stop.set()
                return


# ── entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", default=os.environ.get("RESEARCHER_API_KEY"),
                        help="Researcher API key (default: env RESEARCHER_API_KEY)")
    parser.add_argument("--url", default=_DEFAULT_API_URL, help="API base URL")
    parser.add_argument("--model", default="YiPz/llama3-8b-pokerbench-sft",
                        help="Hugging Face model id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help="Generation budget — v2 emits reasoning text, so default is larger than v1.")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--log-file", default="HUNL200BB_v2.log",
                        help="Path to log file (default: HUNL200BB_v2.log)")
    parser.add_argument("--debug", action="store_true",
                        help="Set log level to DEBUG (logs full raw LLM output every attempt)")
    args = parser.parse_args()

    if not args.key:
        parser.error("Missing API key: pass --key or set RESEARCHER_API_KEY")

    global _json_log_path
    log_path = Path(args.log_file)
    _json_log_path = log_path.with_name(log_path.stem + "_api.jsonl")

    _setup_logging(log_path)
    log.info("API response history → %s", _json_log_path)
    if args.debug:
        log.setLevel(logging.DEBUG)
    torch.manual_seed(args.seed)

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

    headers = {"X-API-Key": args.key}
    with httpx.Client(base_url=args.url.rstrip("/"), headers=headers, timeout=180.0) as client:
        _resume_in_progress(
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
    )
    threads = [
        threading.Thread(target=_worker, kwargs=worker_kw, daemon=True)
        for _ in range(args.concurrency)
    ]
    for t in threads:
        t.start()

    try:
        while not stop.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Interrupt received — finishing in-progress hands …")
    finally:
        stop.set()
        for t in threads:
            t.join()

    n, bb100, aivat_avg = stats.final()
    log.info("=== Final: hands=%d  bb/100=%+.2f  aivat_avg=%+.3f ===", n, bb100, aivat_avg)


if __name__ == "__main__":
    main()
