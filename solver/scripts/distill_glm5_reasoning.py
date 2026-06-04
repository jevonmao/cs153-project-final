"""Generate teacher reasoning traces from GLM-5 for distillation onto an 8B student.

For each {prompt, response, metadata} row in an action_sft.jsonl file:
  1. Parse the ground-truth action from the response (e.g. "<action>check</action>" -> "check").
  2. Call GLM-5 on DigitalOcean's inference endpoint with the same prompt
     PLUS the ground-truth action, asking the model to justify it.
  3. Write a new row whose response is "<think>...reasoning...</think>\\n<action>X</action>".

Designed for production: concurrent (asyncio + httpx), resumable (skips rows already
in the output by line-equivalent input_idx), and cost-aware (running token/$ logs).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import signal
import sys
import time
from pathlib import Path
from typing import Optional

import httpx

DEFAULT_ENDPOINT = "https://inference.do-ai.run/v1/chat/completions"
DEFAULT_MODEL = "glm-5"

# Rough DO pricing for glm-5 (verify before high-volume runs).
PRICE_INPUT_PER_M = 0.60   # $/M input tokens (estimate)
PRICE_OUTPUT_PER_M = 2.20  # $/M output tokens (estimate; includes reasoning)

ACTION_RE = re.compile(r"<action>\s*([^<]+?)\s*</action>", re.IGNORECASE)
# An action tag is "outer" if it appears AFTER the close of any <think> block.
# We treat the *last* <action> tag in the string as the authoritative one.

TEACHER_SYSTEM = """You are a senior poker coach explaining GTO (game-theory-optimal) decisions to a student who is learning heads-up no-limit hold'em at 200BB.

You will receive a complete scenario, including solver context (equity, EV, range advantages, hand-category breakdowns). You will also be told the GTO-optimal action that the solver picked. Your job is to explain WHY this action is correct in clear, concrete poker reasoning.

Structure your reply EXACTLY as:

<think>
A short reasoning trace (3-6 sentences). Cover the elements that actually matter for THIS decision, which may include:
- The hero's hand strength and equity vs villain's range
- Board texture and range-vs-range dynamics
- Position, SPR, and stack implications
- Why the chosen action/sizing beats the realistic alternatives (don't list every option mechanically — focus on the close call)

Interpret the solver numbers; don't just restate them. Use natural poker vocabulary (e.g. "polar range", "bluff catcher", "blocker effects", "range advantage", "thin value"). Be concrete about the scenario, not generic.
</think>
<action>EXACT_ACTION_TOKEN</action>

Where EXACT_ACTION_TOKEN is the action you were told, copied verbatim with no extra words. Output nothing outside the <think> and <action> tags."""

USER_TEMPLATE = """{prompt}

(For your reference: the GTO-optimal action in this spot is `{action}`. Produce the reasoning that justifies it, in the required format.)"""


def parse_action(text: str) -> Optional[str]:
    """Return the action from the LAST <action>...</action> in the text.

    The teacher sometimes emits a tentative <action>X</action> inside its
    <think> block during deliberation and then a final <action>Y</action>
    after </think>. The final one is the authoritative output.
    """
    matches = ACTION_RE.findall(text or "")
    return matches[-1].strip() if matches else None


def count_action_tags(text: str) -> int:
    return len(ACTION_RE.findall(text or ""))


def already_processed(out_path: Path) -> set[int]:
    if not out_path.exists():
        return set()
    done = set()
    with out_path.open() as f:
        for line in f:
            try:
                row = json.loads(line)
                done.add(row["input_idx"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


async def call_teacher(
    client: httpx.AsyncClient,
    endpoint: str,
    key: str,
    model: str,
    prompt: str,
    action: str,
    max_tokens: int,
    temperature: float,
    semaphore: asyncio.Semaphore,
    max_retries: int = 5,
) -> dict:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": TEACHER_SYSTEM},
            {"role": "user", "content": USER_TEMPLATE.format(prompt=prompt, action=action)},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    async with semaphore:
        for attempt in range(max_retries):
            try:
                r = await client.post(endpoint, headers=headers, json=body, timeout=600.0)
                if r.status_code == 429:
                    wait = 2 ** attempt + random.random()
                    await asyncio.sleep(wait)
                    continue
                if r.status_code >= 500:
                    wait = 2 ** attempt + random.random()
                    await asyncio.sleep(wait)
                    continue
                r.raise_for_status()
                return r.json()
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt + random.random())
        raise RuntimeError(f"exhausted retries (last status: {r.status_code if 'r' in dir() else '?'})")


async def process_row(
    idx: int,
    row: dict,
    client: httpx.AsyncClient,
    endpoint: str,
    key: str,
    model: str,
    max_tokens: int,
    temperature: float,
    semaphore: asyncio.Semaphore,
) -> Optional[dict]:
    gt_action = parse_action(row.get("response", ""))
    if not gt_action:
        return {"input_idx": idx, "error": "no ground-truth action parsed"}

    try:
        resp = await call_teacher(
            client, endpoint, key, model, row["prompt"], gt_action,
            max_tokens=max_tokens, temperature=temperature, semaphore=semaphore,
        )
    except Exception as exc:
        return {"input_idx": idx, "error": f"{type(exc).__name__}: {exc}"}

    choice = resp["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish = choice.get("finish_reason")
    usage = resp.get("usage", {})

    teacher_action = parse_action(content)

    # If `content` is empty but we have reasoning, treat reasoning as the trace.
    # Otherwise prefer the structured <think>...</think><action>...</action> in content.
    if content.strip() and "<think>" in content:
        trace_response = content.strip()
    elif reasoning.strip():
        trace_response = f"<think>{reasoning.strip()}</think>\n<action>{gt_action}</action>"
    else:
        return {
            "input_idx": idx,
            "error": "empty content and reasoning",
            "finish_reason": finish,
            "usage": usage,
        }

    # Flag contradictions: teacher emitted a tentative action inside <think>
    # different from the final tag. n_action_tags > 1 → reasoning included a
    # candidate that doesn't match the final output; quality-suspect.
    n_action_tags = count_action_tags(trace_response)

    return {
        "input_idx": idx,
        "prompt": row["prompt"],
        "response": trace_response,
        "ground_truth_action": gt_action,
        "teacher_action": teacher_action,
        "match": teacher_action == gt_action if teacher_action else None,
        "n_action_tags": n_action_tags,
        "metadata": {
            **(row.get("metadata") or {}),
            "teacher": {
                "model": model,
                "finish_reason": finish,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            },
        },
    }


async def main_async(args: argparse.Namespace) -> None:
    key = os.environ.get("DIGITALOCEAN_API_KEY") or os.environ.get("DO_API_KEY")
    if not key:
        sys.exit("FATAL: set DIGITALOCEAN_API_KEY in env")

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load input rows (subject to --start / --limit)
    rows: list[tuple[int, dict]] = []
    with in_path.open() as f:
        for i, line in enumerate(f):
            if i < args.start:
                continue
            if args.limit and len(rows) >= args.limit:
                break
            rows.append((i, json.loads(line)))

    done = already_processed(out_path) if args.resume else set()
    pending = [(i, r) for i, r in rows if i not in done]

    print(f"input            : {in_path}  ({len(rows)} rows loaded)", flush=True)
    print(f"output           : {out_path}", flush=True)
    print(f"already processed: {len(done)}", flush=True)
    print(f"pending          : {len(pending)}", flush=True)
    print(f"model            : {args.model}", flush=True)
    print(f"concurrency      : {args.concurrency}", flush=True)
    print(f"temperature      : {args.temperature}", flush=True)
    print(f"max_tokens       : {args.max_tokens}", flush=True)
    if not pending:
        print("nothing to do.")
        return

    semaphore = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency * 2,
                          max_keepalive_connections=args.concurrency)
    transport = httpx.AsyncHTTPTransport(retries=0)

    # Stats
    stats = {
        "ok": 0, "match": 0, "mismatch": 0, "errors": 0,
        "prompt_tokens": 0, "completion_tokens": 0,
        "start": time.time(),
    }
    out_lock = asyncio.Lock()

    async with httpx.AsyncClient(limits=limits, transport=transport, http2=False) as client:
        # Open output in append mode; flush per row
        out_f = out_path.open("a", buffering=1)

        # Graceful Ctrl-C
        stop_flag = {"stop": False}
        loop = asyncio.get_running_loop()

        def _stop(*_):
            stop_flag["stop"] = True
            print("\n[signal] stopping after in-flight requests finish... (Ctrl-C again to force)", flush=True)
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _stop)
            except NotImplementedError:
                pass

        async def runner(idx: int, row: dict) -> None:
            if stop_flag["stop"]:
                return
            res = await process_row(
                idx, row, client, args.endpoint, key, args.model,
                args.max_tokens, args.temperature, semaphore,
            )
            if res is None:
                return
            async with out_lock:
                out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                if "error" in res:
                    stats["errors"] += 1
                else:
                    stats["ok"] += 1
                    if res.get("match"):
                        stats["match"] += 1
                    else:
                        stats["mismatch"] += 1
                    meta = res.get("metadata", {}).get("teacher", {})
                    stats["prompt_tokens"] += meta.get("prompt_tokens") or 0
                    stats["completion_tokens"] += meta.get("completion_tokens") or 0

                # Progress every N
                total = stats["ok"] + stats["errors"]
                if total % args.log_every == 0:
                    elapsed = time.time() - stats["start"]
                    rate = total / elapsed if elapsed else 0
                    cost = (stats["prompt_tokens"] / 1e6 * PRICE_INPUT_PER_M
                            + stats["completion_tokens"] / 1e6 * PRICE_OUTPUT_PER_M)
                    eta_s = (len(pending) - total) / rate if rate else 0
                    print(
                        f"[{total}/{len(pending)}] ok={stats['ok']} match={stats['match']} "
                        f"mismatch={stats['mismatch']} err={stats['errors']} "
                        f"avg_out_toks={stats['completion_tokens']/max(stats['ok'],1):.0f} "
                        f"~${cost:.2f} @ {rate:.2f}/s  ETA={eta_s/60:.1f}min",
                        flush=True,
                    )

        await asyncio.gather(*(runner(i, r) for i, r in pending))
        out_f.close()

    elapsed = time.time() - stats["start"]
    cost = (stats["prompt_tokens"] / 1e6 * PRICE_INPUT_PER_M
            + stats["completion_tokens"] / 1e6 * PRICE_OUTPUT_PER_M)
    print(f"\ndone in {elapsed/60:.1f} min. ok={stats['ok']} match={stats['match']} "
          f"mismatch={stats['mismatch']} errors={stats['errors']}. "
          f"completion_tokens={stats['completion_tokens']:,}, ~${cost:.2f}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True,
                    help="action_sft.jsonl with {prompt, response, metadata?} per line")
    ap.add_argument("--output", required=True,
                    help="output jsonl; written incrementally and resumable")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--start", type=int, default=0,
                    help="skip the first N rows of input")
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N rows (0 = all)")
    ap.add_argument("--resume", action="store_true",
                    help="skip rows whose input_idx already appears in --output")
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
