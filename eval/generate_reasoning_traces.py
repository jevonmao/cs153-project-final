#!/usr/bin/env python3
"""Generate teacher-style GTO reasoning traces with a DeepSeek (or any OpenAI-
compatible) model, for chain-of-thought distillation.

Unlike the benchmark (`gto_dataset_eval_api_models.py`), the teacher here does
**not** decide the action. Each example is fed the game situation *and the
known-correct solver action*, and is asked only to **explain why that action
is optimal** — grounding the rationale in the hole cards, board texture,
position, pot odds / stack depth, and action history.

This "teacher forcing" matters: in the open-ended benchmark, DeepSeek's
hand-reading was usually sound but it talked itself into risk-averse folds /
checks (e.g. 334 `call→fold`, 157 `bet→check`). Conditioning on the gold
action removes that divergence — every produced trace supports the correct
move, which is what a student model should imitate.

Input
-----
A ShareGPT JSONL produced by `prepare_training_data.py` (the canonical "gtow
dataset" in training form). Each line:

    {"conversations": [ {"from":"system", ...},
                        {"from":"human",  "value": "<game scenario>"},
                        {"from":"gpt",    "value": "<action>bet 231</action>"} ],
     "hand_id":..., "street":..., "position":..., "board_cards":..., "hole_cards":...}

The human turn's terse tail ("Do not explain your answer.\nYour optimal action
is:") is rewritten into a teacher instruction that reveals the gold action.

Output
------
1. A trace JSONL (`--out`), one record per example, **appended as each call
   completes** (crash-safe) and **resumable** (reruns skip done `ex_idx`):

       {"ex_idx", "hand_id", "street", "position",
        "gold_action": "bet 231",
        "reasoning": "<teacher prose, no action tag>",
        "cot_completion": "<reasoning>\n\n<action>bet 231</action>",
        "prompt": "<game scenario fed to the teacher>",
        "board_cards", "hole_cards", "ok"}

2. Optionally (`--cot-out`), an assembled ShareGPT CoT training file: the same
   system/human turns with the gpt turn replaced by `cot_completion`, ready to
   fine-tune a reasoning student. Built from the trace file after generation,
   so it always reflects every completed trace (even across resumed runs).

Usage
-----
  conda activate hunl-sft        # only needs `openai`; no torch
  cd cs153-project

  # Smoke test against the prior DeepSeek deployment (Azure AI Foundry):
  python eval/generate_reasoning_traces.py \
      --provider azure --model DeepSeek-V4-Pro \
      --input researcher-api-client/src/data/training_v4/train.jsonl \
      --out   eval/results/reasoning_traces_v4_train.jsonl \
      --limit 5

  # Full run + assemble the CoT training file:
  python eval/generate_reasoning_traces.py \
      --provider azure --model DeepSeek-V4-Pro \
      --input researcher-api-client/src/data/training_v4/train.jsonl \
      --out   eval/results/reasoning_traces_v4_train.jsonl \
      --cot-out researcher-api-client/src/data/training_v4_cot/train.jsonl \
      --concurrency 10
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_api_client import (  # noqa: E402
    FatalAPIError,
    call_one,
    make_client,
    prose_minus_action,
    resolve_use_responses,
)

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(line_buffering=True)
    except Exception:  # noqa: BLE001
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("generate_reasoning_traces")

_ACTION_TAG_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)

# The terse tail prepare_training_data.py bakes into every human turn. We strip
# it so the teacher instruction can take its place.
_NO_EXPLAIN = "Do not explain your answer.\nYour optimal action is:"

_TEACHER_SYSTEM = (
    "You are a specialist in Heads Up No Limit Texas Hold'em. You are shown a "
    "game scenario and the known-optimal action for that spot, and you explain "
    "the reasoning behind that action — using the same plain language and "
    "terminology the scenario uses to describe the hand."
)

# Appended to the (tail-stripped) game scenario. Reveals the gold action and
# asks for a grounded justification — no decision-making, no hedging.
_TEACHER_INSTRUCTION = (
    "The optimal action in this spot is: {gold}.\n\n"
    "Explain step by step WHY this is the correct action. Ground your "
    "explanation in the specific hole cards, board texture, position, pot odds "
    "and stack depth, and the action history above. Treat this action as "
    "correct — do not second-guess it, hedge, or suggest a different action. "
    "Write in the second person as the player reasoning about your own decision; "
    "do NOT refer to 'the solver', 'GTO', or any external authority — just give "
    "the poker logic.\n"
    "Match the language and terminology of the scenario above:\n"
    "- Refer to cards by their full names exactly as the scenario does (e.g. "
    "'Nine of Diamond', 'Queen of Spade'). Do NOT use shorthand like '96o', "
    "'Q9s', 'T9o', or suit-letter notation like 'Kh'.\n"
    "- State bet, pot, and stack amounts in chips, as the scenario does. Do NOT "
    "use big blinds, 'bb', or raise multipliers like '2.25x'. For stack depth, "
    "say e.g. 'with 19,650 chips behind' or 'deep-stacked' — never '200 big blinds'.\n"
    "- Use the same plain vocabulary as the scenario (positions 'SB'/'BB', "
    "'pot', 'stack', 'flop'/'turn'/'river').\n"
    "Write 3-6 sentences of concise, concrete analysis. Do not repeat the "
    "action or use <action> tags; give only the reasoning."
)


def _gold_action_text(gpt_turn: str) -> str | None:
    """Inner text of the gpt turn's <action>…</action> (e.g. 'bet 231')."""
    m = _ACTION_TAG_RE.search(gpt_turn or "")
    return m.group(1).strip() if m else None


def _build_teacher_messages(human_prompt: str, gold: str) -> tuple[str, list[dict]]:
    """Return (scenario_fed_to_teacher, chat messages)."""
    scenario = human_prompt
    if _NO_EXPLAIN in scenario:
        scenario = scenario.replace(_NO_EXPLAIN, "").rstrip()
    else:  # defensive: drop a trailing "Your optimal action is:" if present
        scenario = re.sub(r"Your optimal action is:\s*$", "", scenario).rstrip()
    user = scenario + "\n\n" + _TEACHER_INSTRUCTION.format(gold=gold)
    return scenario, [
        {"role": "system", "content": _TEACHER_SYSTEM},
        {"role": "user", "content": user},
    ]


def _turns(rec: dict) -> dict[str, str]:
    """Map a ShareGPT record's conversations to {role: value}."""
    return {c["from"]: c["value"] for c in rec.get("conversations", [])}


def _load_dataset(path: Path, limit: int | None,
                  shard_id: int = 0, n_shards: int = 1) -> list[dict]:
    """Load usable examples for one shard.

    Round-robin sharding by global line index (shard owns lines where
    ``line_idx % n_shards == shard_id``) so every shard gets a representative
    mix of streets/positions/actions rather than a contiguous block. The
    stored ``ex_idx`` is the global line number, so per-shard trace files merge
    without collision and stay independently resumable.
    """
    examples: list[dict] = []
    global_idx = -1
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            global_idx += 1
            if global_idx % n_shards != shard_id:
                continue
            rec = json.loads(line)
            turns = _turns(rec)
            human = turns.get("human")
            gold = _gold_action_text(turns.get("gpt", ""))
            if not human or not gold:
                continue  # skip rows without a usable prompt + gold action
            examples.append({
                "ex_idx": global_idx,
                "human": human,
                "gold": gold,
                "gpt_turn": turns.get("gpt", ""),
                "system": turns.get("system", ""),
                "hand_id": rec.get("hand_id"),
                "street": rec.get("street"),
                "position": rec.get("position"),
                "board_cards": rec.get("board_cards", ""),
                "hole_cards": rec.get("hole_cards"),
            })
            if limit is not None and len(examples) >= limit:
                break
    return examples


def _assemble_cot(trace_path: Path, cot_path: Path) -> int:
    """Build a ShareGPT CoT training file from a trace JSONL.

    The student is trained to emit reasoning *then* the action, so the human
    turn keeps the teacher instruction (reasoning-then-action) and the gpt turn
    becomes `<reasoning>\n\n<action>…</action>`. Inference must use the same
    reasoning-then-action prompt for train/inference parity.
    """
    cot_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(trace_path) as fin, open(cot_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("ok") or not r.get("reasoning"):
                continue
            # The human turn fed to the student mirrors the teacher prompt
            # (scenario + reveal-free reasoning instruction).
            scenario = r["prompt"]
            human = (scenario + "\n\n"
                     "Explain your reasoning step by step, then give your final "
                     "decision wrapped in <action></action> tags.")
            example = {
                "conversations": [
                    {"from": "system", "value": _TEACHER_SYSTEM},
                    {"from": "human", "value": human},
                    {"from": "gpt", "value": r["cot_completion"]},
                ],
                "hand_id": r.get("hand_id"),
                "street": r.get("street"),
                "position": r.get("position"),
                "board_cards": r.get("board_cards", ""),
                "hole_cards": r.get("hole_cards"),
            }
            fout.write(json.dumps(example) + "\n")
            n += 1
    return n


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", default="azure",
                   choices=["openai", "azure", "digitalocean"])
    p.add_argument("--model", default="DeepSeek-V4-Pro",
                   help="Model id (with --provider azure, the deployment name)")
    p.add_argument("--api", default="auto", choices=["auto", "chat", "responses"])
    p.add_argument("--input", type=Path, required=True,
                   help="ShareGPT JSONL from prepare_training_data.py")
    p.add_argument("--shard-id", type=int, default=0,
                   help="Which shard this task owns (0-indexed, default 0)")
    p.add_argument("--n-shards", type=int, default=1,
                   help="Total number of shards (default 1 = no sharding)")
    p.add_argument("--out", type=Path, required=True,
                   help="Trace JSONL (appended/resumed)")
    p.add_argument("--cot-out", type=Path, default=None,
                   help="Also assemble a ShareGPT CoT training file here")
    p.add_argument("--max-tokens", type=int, default=700,
                   help="Max teacher prose tokens (chat models)")
    p.add_argument("--reasoning-effort", default="medium",
                   choices=["minimal", "low", "medium", "high"])
    p.add_argument("--max-output-tokens", type=int, default=8000,
                   help="Token budget for reasoning models")
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--stats-every", type=int, default=20)
    p.add_argument("--limit", type=int, default=None, help="Cap examples (smoke runs)")
    p.add_argument("--fresh", action="store_true",
                   help="Ignore an existing --out and start over (default: resume)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.input.exists():
        sys.exit(f"input not found: {args.input}")

    client = make_client(args.provider)
    use_responses = resolve_use_responses(args.api, args.model)
    if args.provider == "digitalocean" and use_responses:
        log.warning("digitalocean has no Responses API — using Chat Completions")
        use_responses = False

    log.info("Loading dataset from %s", args.input)
    examples = _load_dataset(args.input, args.limit, args.shard_id, args.n_shards)
    if args.n_shards > 1:
        log.info("  shard %d/%d", args.shard_id, args.n_shards)
    log.info("  %d usable examples (prompt + gold action)", len(examples))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    progress_log = args.out.with_name(args.out.stem + ".progress.log")

    done_idx: set[int] = set()
    if args.out.exists():
        if args.fresh:
            args.out.unlink()
            progress_log.unlink(missing_ok=True)
            log.info("--fresh: removed existing %s", args.out.name)
        else:
            with open(args.out) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # tolerate a truncated final line
                    if isinstance(rec.get("ex_idx"), int):
                        done_idx.add(rec["ex_idx"])
            if done_idx:
                log.info("Resuming: %d done, %d remaining",
                         len(done_idx), len(examples) - len(done_idx))

    todo = [i for i in range(len(examples)) if examples[i]["ex_idx"] not in done_idx]

    log.info("Provider: %s | Model: %s | %s API | concurrency: %d",
             args.provider, args.model,
             "Responses" if use_responses else "Chat Completions", args.concurrency)

    aborted = False
    done = 0
    if todo:
        def _work(idx: int) -> tuple[int, dict]:
            ex = examples[idx]
            scenario, messages = _build_teacher_messages(ex["human"], ex["gold"])
            error = None
            try:
                text, _ = call_one(
                    client, args.model, messages,
                    use_responses=use_responses,
                    max_tokens=args.max_tokens,
                    reasoning_effort=args.reasoning_effort,
                    max_output_tokens=args.max_output_tokens,
                )
            except FatalAPIError:
                raise  # quota/auth/missing deployment — let main abort the run
            except Exception as exc:  # noqa: BLE001
                # Permanent per-example failure (e.g. Azure content_filter block,
                # or retries exhausted). Record it as ok=False so it counts as
                # done — resume skips it instead of re-crashing on every rerun.
                text, error = "", str(exc)[:300]
            reasoning = prose_minus_action(text)  # drop any stray action tag
            ok = bool(reasoning)
            cot = (reasoning + "\n\n" + ex["gpt_turn"]) if ok else ""
            rec = {
                "ex_idx": ex["ex_idx"],
                "hand_id": ex["hand_id"],
                "street": ex["street"],
                "position": ex["position"],
                "gold_action": ex["gold"],
                "reasoning": reasoning,
                "cot_completion": cot,
                "prompt": scenario,
                "board_cards": ex["board_cards"],
                "hole_cards": ex["hole_cards"],
                "ok": ok,
            }
            if error:
                rec["error"] = error
            return idx, rec

        t0 = time.perf_counter()
        n_ok = 0
        out_f = open(args.out, "a")
        try:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = {pool.submit(_work, i): i for i in todo}
                for fut in as_completed(futures):
                    try:
                        idx, rec = fut.result()
                    except FatalAPIError as exc:
                        log.error("Fatal API error — aborting (retrying won't help). "
                                  "Fix the cause, then rerun to resume.\n  %s", exc)
                        aborted = True
                        for f in futures:
                            f.cancel()
                        break
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    done += 1
                    n_ok += int(rec["ok"])
                    n_seen = len(done_idx) + done
                    if n_seen % args.stats_every == 0 or done == len(todo):
                        rate = done / (time.perf_counter() - t0)
                        eta_min = (len(examples) - n_seen) / rate / 60 if rate > 0 else 0.0
                        line = (f"[stats] {n_seen}/{len(examples)}  |  "
                                f"ok {n_ok}/{done}  |  {rate:.2f} ex/s  ETA {eta_min:.0f}m")
                        log.info(line)
                        with open(progress_log, "a") as pf:
                            pf.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + line + "\n")
        finally:
            out_f.close()
        log.info("Wrote %d new trace(s) in %.0f s → %s",
                 done, time.perf_counter() - t0, args.out)
    else:
        log.info("Nothing to run — all %d examples already traced", len(examples))

    if aborted:
        log.error("Partial: %d / %d done. Rerun the same command to resume.",
                  len(done_idx) + done, len(examples))
        sys.exit(1)

    if args.cot_out:
        n = _assemble_cot(args.out, args.cot_out)
        log.info("Assembled CoT training file: %d examples → %s", n, args.cot_out)


if __name__ == "__main__":
    main()
