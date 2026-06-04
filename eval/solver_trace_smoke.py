#!/usr/bin/env python3
"""Smoke test: generate reasoning traces for solver SFT examples and compare models.

Reads from the solver SFT format (prompt/response/metadata) rather than the
GTOW ShareGPT format. Runs two models in parallel, writes per-model trace
JSONLs, and prints a side-by-side comparison at the end.

Usage:
    conda activate pokerLLM
    cd cs153-project

    python eval/solver_trace_smoke.py \\
        --input logs/eval/solver_trace_smoke_sample.jsonl \\
        --models azure:DeepSeek-V4-Pro openai:gpt-5.2 \\
        --limit 5 \\
        --out-dir logs/eval/solver_traces
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_api_client import FatalAPIError, call_one, make_client, resolve_use_responses

# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------

_TEACHER_SYSTEM = (
    "You are a specialist in Heads Up No Limit Texas Hold'em. You are shown a "
    "game scenario and the known-optimal action for that spot, and you explain "
    "the reasoning behind that action — using the same plain language and "
    "terminology the scenario uses to describe the hand."
)

_TERSE_TAIL = "Do not explain your answer.\nYour optimal action is:"

_TEACHER_INSTRUCTION = (
    "The optimal action in this spot is: {gold}.\n\n"
    "Explain step by step WHY this is the correct action. Ground your "
    "explanation in the specific hole cards, board texture, position, pot odds "
    "and stack depth, and the action history above. Treat this "
    "action as correct — do not second-guess it, hedge, or suggest a different "
    "action. Write in the second person as the player reasoning about your own "
    "decision; do NOT refer to 'the solver', 'GTO', or any external authority "
    "— just give the poker logic.\n"
    "Match the language and terminology of the scenario above:\n"
    "- Refer to cards by their full names exactly as the scenario does (e.g. "
    "'Nine of Diamond', 'Queen of Spade'). Do NOT use shorthand like '96o', "
    "'Q9s', or suit-letter notation like 'Kh'.\n"
    "- State bet, pot, and stack amounts in chips. Do NOT use big blinds or "
    "raise multipliers.\n"
    "Write 3-6 sentences of concise, concrete analysis. Do not repeat the "
    "action or use <action> tags; give only the reasoning."
)


def _build_messages(prompt: str, gold: str) -> tuple[str, list[dict]]:
    scenario = prompt
    if _TERSE_TAIL in scenario:
        scenario = scenario.replace(_TERSE_TAIL, "").rstrip()
    user = scenario + "\n\n" + _TEACHER_INSTRUCTION.format(gold=gold)
    return scenario, [
        {"role": "system", "content": _TEACHER_SYSTEM},
        {"role": "user",   "content": user},
    ]


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

import re
_ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)


def _load(path: Path, limit: int | None,
          shard_id: int = 0, n_shards: int = 1) -> list[dict]:
    """Load examples for one shard.

    Round-robin sharding by global line index so every shard gets a
    representative mix of matchups/streets/actions — not a contiguous
    block (which would cluster by whatever order the file was written).
    `ex_idx` is the global line number so records merge correctly across
    shards without collision.
    """
    rows = []
    global_idx = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if global_idx % n_shards == shard_id:
                d = json.loads(line)
                m = _ACTION_RE.search(d.get("response", ""))
                if m:
                    rows.append({
                        "ex_idx":  global_idx,
                        "prompt":  d["prompt"],
                        "gold":    m.group(1).strip(),
                        "metadata": d.get("metadata", {}),
                    })
            global_idx += 1
            if limit and len(rows) >= limit:
                break
    return rows


# ---------------------------------------------------------------------------
# Per-model run
# ---------------------------------------------------------------------------

def run_model(
    examples: list[dict],
    provider: str,
    model: str,
    out_path: Path,
    *,
    max_tokens: int = 700,
    reasoning_effort: str = "medium",
    max_output_tokens: int = 8000,
    concurrency: int = 5,
) -> list[dict]:
    client = make_client(provider)
    use_responses = resolve_use_responses("auto", model)
    print(f"\n[{model}] provider={provider}  responses_api={use_responses}  "
          f"concurrency={concurrency}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[int, dict] = {}
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    r = json.loads(line.strip())
                    done[r["ex_idx"]] = r
                except Exception:
                    pass
        if done:
            print(f"[{model}] resuming: {len(done)} already done, "
                  f"{len(examples) - len(done)} remaining")

    todo = [ex for ex in examples if ex["ex_idx"] not in done]

    def _work(ex: dict) -> tuple[int, dict]:
        scenario, messages = _build_messages(ex["prompt"], ex["gold"])
        try:
            text, _ = call_one(
                client, model, messages,
                use_responses=use_responses,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                max_output_tokens=max_output_tokens,
            )
            reasoning = _ACTION_RE.sub("", text).strip()
            ok = bool(reasoning)
        except FatalAPIError:
            raise
        except Exception as exc:
            reasoning, ok = "", False
        return ex["ex_idx"], {
            "ex_idx":      ex["ex_idx"],
            "gold_action": ex["gold"],
            "reasoning":   reasoning,
            "ok":          ok,
            "metadata":    ex["metadata"],
            "scenario":    scenario,
        }

    results = dict(done)
    n_done = len(done)
    with open(out_path, "a") as out_f, ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(_work, ex): ex["ex_idx"] for ex in todo}
        for fut in as_completed(futures):
            try:
                gidx, rec = fut.result()
            except FatalAPIError as exc:
                print(f"[{model}] FATAL: {exc}")
                break
            results[gidx] = rec
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            n_done += 1
            if n_done % 50 == 0 or n_done <= 10:
                print(f"[{model}] {n_done}/{len(examples)}  "
                      f"action={rec['gold_action']!r}  ok={rec['ok']}")

    return [results[ex["ex_idx"]] for ex in examples if ex["ex_idx"] in results]


# ---------------------------------------------------------------------------
# Comparison printer
# ---------------------------------------------------------------------------

def _fmt_trace(r: dict, width: int = 72) -> str:
    m = r["metadata"]
    header = (f"  matchup={m.get('matchup','?')}  street={m.get('street','?')}  "
              f"board={m.get('board','?')}  to_act={m.get('to_act','?')}  "
              f"hand={m.get('hero_hand','?')}  freq={m.get('action_freq','?')}")
    body = textwrap.fill(r["reasoning"] or "(empty)", width=width,
                         initial_indent="  ", subsequent_indent="  ")
    return header + "\n" + body


def print_comparison(examples: list[dict],
                     all_traces: list[list[dict]],
                     labels: list[str]) -> None:
    sep = "=" * 80
    for i, ex in enumerate(examples):
        print(f"\n{sep}")
        print(f"Example {i}  |  gold: {ex['gold']!r}")
        for label, traces in zip(labels, all_traces):
            r = traces[i] if i < len(traces) else {}
            print(f"{'─'*40} {label}")
            print(_fmt_trace(r) if r else "  (missing)")
    print(sep)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_model_spec(spec: str) -> tuple[str, str]:
    """'azure:DeepSeek-V4-Pro' → ('azure', 'DeepSeek-V4-Pro')"""
    if ":" in spec:
        provider, model = spec.split(":", 1)
        return provider, model
    return "openai", spec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input",  type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True,
                    metavar="PROVIDER:MODEL",
                    help="One or more model specs, e.g. 'azure:DeepSeek-V4-Pro openai:gpt-5.2 openai:gpt-5.4-pro'")
    ap.add_argument("--limit",    type=int, default=None)
    ap.add_argument("--shard-id", type=int, default=0,
                    help="Which shard this task owns (0-indexed, default 0)")
    ap.add_argument("--n-shards", type=int, default=1,
                    help="Total number of shards (default 1 = no sharding)")
    ap.add_argument("--out-dir",  type=Path, default=Path("logs/eval/solver_traces"))
    ap.add_argument("--out-file", type=Path, default=None,
                    help="Override output path for a single-model run (useful for array jobs)")
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--reasoning-effort", default="medium",
                    choices=["minimal", "low", "medium", "high"])
    args = ap.parse_args()

    examples = _load(args.input, args.limit, args.shard_id, args.n_shards)
    print(f"Loaded {len(examples)} examples from {args.input}")

    all_traces = []
    labels = []
    for spec in args.models:
        provider, model = _parse_model_spec(spec)
        if args.out_file and len(args.models) == 1:
            out_path = args.out_file
        else:
            out_path = args.out_dir / f"{model.replace('/', '_')}_traces.jsonl"
        traces = run_model(examples, provider, model, out_path,
                           concurrency=args.concurrency,
                           reasoning_effort=args.reasoning_effort)
        all_traces.append(traces)
        labels.append(model)

    print_comparison(examples, all_traces, labels)


if __name__ == "__main__":
    main()
