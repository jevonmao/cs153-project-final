#!/usr/bin/env python3
"""Benchmark an OpenAI / Azure AI Foundry / DigitalOcean model on the GTO test set.

Same test set, prompts, action parsing, and metrics as `gto_dataset_eval_local_models.py`, so
the `openai_<model>.jsonl` it writes drops straight into `eval/results/` and is
picked up by `gto_dataset_eval_analyze.py` alongside the local-model results.

Providers (`--provider`):

  * openai (default) — public OpenAI API. Reads `OPENAI_API_KEY` from .env.
  * azure            — Azure AI Foundry / Azure OpenAI. Reads from .env:
        AZURE_OPENAI_ENDPOINT      (e.g. https://<res>.openai.azure.com/ or
                                    https://<res>.services.ai.azure.com/)
        AZURE_OPENAI_API_KEY
        AZURE_OPENAI_API_VERSION   (optional; default 2025-04-01-preview)
    With --provider azure, --model is the Azure **deployment name**.
  * digitalocean     — DigitalOcean Gradient AI serverless inference. Reads:
        DIGITALOCEAN_API_KEY       (a DigitalOcean model access key;
                                    DO_INFERENCE_API_KEY also accepted)
        DIGITALOCEAN_ENDPOINT      (optional; default
                                    https://inference.do-ai.run/v1)
    With --provider digitalocean, --model is a DigitalOcean model id
    (e.g. llama3.3-70b-instruct). The Responses API is OpenAI-only, so
    digitalocean always uses Chat Completions.

Two model families are handled:

  * Classic chat models (gpt-4.1, gpt-4o) — Chat Completions API, temperature 0.
  * Reasoning / GPT-5+ models (gpt-5.5, o3, ...) — Responses API. With
    --emit-reasoning the prompt asks the model to write its reasoning before
    the action, so a reasoning trace is captured for every decision.

The API is auto-detected from the model name; override with --api when an
Azure deployment has a name that doesn't reveal the model family.

Robustness:
  * Results are appended to the output JSONL **as each call completes**, so a
    crash never loses finished work.
  * Reruns **auto-resume** — examples already in the output file are skipped.
    Pass --fresh to start over.
  * An `insufficient_quota` error aborts immediately with a clear message
    (retrying a billing problem is pointless); finished work is kept, and a
    later rerun resumes from there.

Usage
-----
  conda activate hunl-sft
  cd cs153-project

  # Use --no-capture-output so progress is visible (conda buffers otherwise):
  conda run --no-capture-output -n hunl-sft \\
      python eval/gto_dataset_eval_api_models.py --model gpt-5.5 --emit-reasoning

  python eval/gto_dataset_eval_api_models.py --model gpt-4.1
  python eval/gto_dataset_eval_api_models.py --model gpt-5.5 --limit 50      # smoke
  python eval/gto_dataset_eval_api_models.py --model gpt-5.5 --fresh         # ignore resume

  # Azure AI Foundry — --model is the deployment name:
  python eval/gto_dataset_eval_api_models.py --provider azure --model my-gpt5-deployment \\
      --emit-reasoning --api responses

  python eval/gto_dataset_eval_analyze.py                                  # comparison
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gto_dataset_eval_local_models import (  # noqa: E402
    ParsedAction,
    _compute_metrics,
    _direction,
    _extract_action_text,
    _load_test_set,
    _parse_action,
    _DEFAULT_TEST_FILE,
    _DEFAULT_OUT_DIR,
)
from llm_api_client import (  # noqa: E402
    FatalAPIError,
    call_one as _call_one,
    make_client as _make_client,
    prose_minus_action as _prose_minus_action,
    resolve_use_responses as _resolve_use_responses,
)

# Line-buffer stdout/stderr so progress is visible even when the output is
# captured to a pipe rather than a terminal.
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
log = logging.getLogger("gto_dataset_eval_api_models")

# When --emit-reasoning is set, the dataset's terse "Do not explain your
# answer." instruction is swapped for one that asks the model to reason out
# loud first, then give the action in tags. This guarantees a reasoning trace
# for every decision (vs. the API reasoning summary, which is best-effort).
_NO_EXPLAIN = "Do not explain your answer.\nYour optimal action is:"
_EMIT_REASONING_INSTRUCTION = (
    "First, explain your reasoning step by step — hand strength, position, "
    "board texture, and the action so far. Then, on a new line, give your "
    "final decision wrapped in <action></action> tags, for example "
    "<action>raise 350</action>, <action>call</action>, or <action>check</action>."
)
_EMIT_REASONING_SYSTEM = (
    "You are an expert poker player. Explain your reasoning, then give your "
    "final action wrapped in <action></action> tags."
)


def _rewrite_for_reasoning(messages: list[dict]) -> list[dict]:
    """Rewrite the system + user turns to ask the model to emit its reasoning.

    The game scenario is untouched; only the trailing instruction changes.
    """
    out: list[dict] = []
    for m in messages:
        if m["role"] == "system":
            out.append({"role": "system", "content": _EMIT_REASONING_SYSTEM})
        elif m["role"] == "user":
            content = m["content"]
            if _NO_EXPLAIN in content:
                content = content.replace(_NO_EXPLAIN, _EMIT_REASONING_INSTRUCTION)
            else:  # defensive — append if the dataset wording ever changes
                content = content.rstrip() + "\n\n" + _EMIT_REASONING_INSTRUCTION
            out.append({"role": "user", "content": content})
        else:
            out.append(dict(m))
    return out


# ---------------------------------------------------------------------------
# Result records / scoring
# ---------------------------------------------------------------------------

def _build_record(ex_idx: int, ex: dict, generated: str, reasoning: str | None) -> dict:
    """One scored per-example record in the shared gto_dataset_eval format."""
    gen = generated or ""
    action_text = _extract_action_text(gen)
    pred = _parse_action(action_text)
    gold = ex["gold_parsed"]
    return {
        "ex_idx":       ex_idx,
        "street":       ex["street"],
        "position":     ex["position"],
        "gold_raw":     ex["gold_raw"],
        "gold_type":    gold.action_type,
        "gold_amount":  gold.amount,
        "generated":    gen,
        "reasoning":    reasoning,        # None for classic chat models
        "pred_text":    action_text,
        "pred_type":    pred.action_type,
        "pred_amount":  pred.amount,
        "type_correct": pred.action_type == gold.action_type,
        "dir_correct":  _direction(pred.action_type) == _direction(gold.action_type),
    }


def _emit_progress_stats(n_done: int, n_total: int, type_c: int, dir_c: int,
                         parsed: int, rate: float, progress_log: Path) -> None:
    """Log running summary statistics to the console AND append them to the
    per-model .progress.log file."""
    eta_min = (n_total - n_done) / rate / 60 if rate > 0 else 0.0
    line = (f"[stats] {n_done}/{n_total}  |  "
            f"type_acc {type_c / n_done * 100:5.1f}%  |  "
            f"dir_acc {dir_c / n_done * 100:5.1f}%  |  "
            f"parse {parsed / n_done * 100:5.1f}%  |  "
            f"{rate:.2f} ex/s  ETA {eta_min:.0f}m")
    log.info(line)
    with open(progress_log, "a") as pf:
        pf.write(time.strftime("%Y-%m-%d %H:%M:%S  ") + line + "\n")


def _score_from_file(results_path: Path) -> tuple[list, list, list, int]:
    """Read a results JSONL back and rebuild (predictions, golds, parse_ok, n_traces)."""
    predictions, golds, parse_ok = [], [], []
    n_traces = 0
    with open(results_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            predictions.append(ParsedAction(r["pred_type"], r.get("pred_amount"), r.get("pred_text") or ""))
            golds.append(ParsedAction(r["gold_type"], r.get("gold_amount"), ""))
            parse_ok.append(r.get("pred_text") is not None)
            if r.get("reasoning"):
                n_traces += 1
    return predictions, golds, parse_ok, n_traces


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--provider",   default="openai",
                   choices=["openai", "azure", "digitalocean"],
                   help="API provider: openai (public API), azure (Azure AI "
                        "Foundry), or digitalocean (Gradient AI inference)")
    p.add_argument("--model",      default="gpt-4.1",
                   help="Model ID; with --provider azure the deployment name, "
                        "with --provider digitalocean a DigitalOcean model id")
    p.add_argument("--api",        default="auto", choices=["auto", "chat", "responses"],
                   help="Which API to use; 'auto' detects from the model name. "
                        "Set explicitly for Azure deployments with custom names.")
    p.add_argument("--test-file",  type=Path, default=_DEFAULT_TEST_FILE)
    p.add_argument("--out-dir",    type=Path, default=_DEFAULT_OUT_DIR)
    p.add_argument("--max-tokens", type=int, default=40,
                   help="Max answer tokens for classic chat models")
    p.add_argument("--reasoning-effort", default="medium",
                   choices=["minimal", "low", "medium", "high"],
                   help="Reasoning effort for reasoning models (default: medium)")
    p.add_argument("--emit-reasoning", action="store_true",
                   help="Instruct the model (via the prompt) to write its "
                        "reasoning before the action, guaranteeing a reasoning "
                        "trace for every decision. Note: this changes the "
                        "prompt, so the accuracy is 'reasoning-allowed' rather "
                        "than strictly comparable to the fixed-prompt runs.")
    p.add_argument("--max-output-tokens", type=int, default=8000,
                   help="Token budget for reasoning models (reasoning + answer)")
    p.add_argument("--concurrency", type=int, default=10, help="Parallel API requests")
    p.add_argument("--stats-every", type=int, default=20,
                   help="Emit running summary statistics every N completed "
                        "decisions, to the console and the .progress.log file")
    p.add_argument("--postflop-only", action="store_true",
                   help="Drop preflop examples; output file gets a '_postflop' suffix "
                        "so it does not overwrite the full-set run.")
    p.add_argument("--limit",      type=int, default=None, help="Limit examples (smoke runs)")
    p.add_argument("--fresh",      action="store_true",
                   help="Ignore any existing output file and start over "
                        "(default: resume, skipping examples already done)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.test_file.exists():
        sys.exit(f"Test file not found: {args.test_file}")

    client = _make_client(args.provider)
    use_responses = _resolve_use_responses(args.api, args.model)
    if args.provider == "digitalocean" and use_responses:
        # DigitalOcean's inference endpoint only implements Chat Completions.
        log.warning("digitalocean provider does not support the Responses API "
                    "— using Chat Completions instead")
        use_responses = False

    log.info("Loading test set from %s", args.test_file)
    examples = _load_test_set(args.test_file, args.limit)
    log.info("  %d examples loaded", len(examples))
    if args.postflop_only:
        before = len(examples)
        examples = [e for e in examples if e["street"] != "preflop"]
        log.info("  postflop-only filter: %d -> %d", before, len(examples))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Prefix non-OpenAI runs so they don't collide with same-named OpenAI runs.
    slug = args.model.replace("/", "_")
    if args.provider == "azure":
        slug = f"azure-{slug}"
    elif args.provider == "digitalocean":
        slug = f"do-{slug}"
    if args.postflop_only:
        slug = f"{slug}_postflop"
    results_path = args.out_dir / f"openai_{slug}.jsonl"
    progress_log = results_path.with_name(results_path.stem + ".progress.log")

    # Resume: which example indices are already in the output file?
    # Also seed the running-stats counters from any already-done records.
    done_idx: set[int] = set()
    run_type_c = run_dir_c = run_parsed = 0
    if results_path.exists():
        if args.fresh:
            results_path.unlink()
            progress_log.unlink(missing_ok=True)
            log.info("--fresh: removed existing %s", results_path.name)
        else:
            with open(results_path) as f:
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
                        run_type_c += int(bool(rec.get("type_correct")))
                        run_dir_c  += int(bool(rec.get("dir_correct")))
                        run_parsed += int(rec.get("pred_text") is not None)
            if done_idx:
                log.info("Resuming: %d already done, %d remaining",
                         len(done_idx), len(examples) - len(done_idx))

    todo = [i for i in range(len(examples)) if i not in done_idx]

    log.info("Provider: %s  |  Model: %s  |  %s API  |  concurrency: %d%s%s",
             args.provider,
             args.model,
             "Responses" if use_responses else "Chat Completions",
             args.concurrency,
             f"  |  reasoning_effort={args.reasoning_effort}" if use_responses else "",
             "  |  emit-reasoning prompt" if args.emit_reasoning else "")

    aborted = False
    if todo:
        # --emit-reasoning makes the model write prose; a 40-token cap is far
        # too small. Give classic chat models room too.
        max_tokens = max(args.max_tokens, 700) if args.emit_reasoning else args.max_tokens
        emit_reasoning = args.emit_reasoning

        def _work(idx: int) -> tuple[int, str, str | None]:
            messages = examples[idx]["messages"]
            if emit_reasoning:
                messages = _rewrite_for_reasoning(messages)
            text, api_summary = _call_one(
                client, args.model, messages,
                use_responses=use_responses,
                max_tokens=max_tokens,
                reasoning_effort=args.reasoning_effort,
                max_output_tokens=args.max_output_tokens,
            )
            rsn = _prose_minus_action(text) if emit_reasoning else api_summary
            return idx, text, (rsn or None)

        t0 = time.perf_counter()
        done = 0
        # Append mode + per-line flush: finished work survives any crash.
        out_f = open(results_path, "a")
        try:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = {pool.submit(_work, i): i for i in todo}
                for fut in as_completed(futures):
                    try:
                        idx, text, rsn = fut.result()
                    except FatalAPIError as exc:
                        log.error("Fatal API error — aborting (retrying won't help). "
                                  "Fix the cause, then rerun to resume.\n  %s", exc)
                        aborted = True
                        for f in futures:       # cancel work not yet started
                            f.cancel()
                        break
                    except Exception as exc:
                        # Non-fatal errors (e.g. Azure content_filter false-positive):
                        # log and record as unparsed rather than crashing the run.
                        idx = futures[fut]
                        log.warning("Skipping example %d after unrecoverable error: %s", idx, exc)
                        text, rsn = "", None
                    rec = _build_record(idx, examples[idx], text, rsn)
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    done += 1
                    run_type_c += int(bool(rec["type_correct"]))
                    run_dir_c  += int(bool(rec["dir_correct"]))
                    run_parsed += int(rec["pred_text"] is not None)
                    n_seen = len(done_idx) + done
                    if n_seen % args.stats_every == 0 or done == len(todo):
                        rate = done / (time.perf_counter() - t0)
                        _emit_progress_stats(n_seen, len(examples), run_type_c,
                                             run_dir_c, run_parsed, rate, progress_log)
        finally:
            out_f.close()

        elapsed = time.perf_counter() - t0
        log.info("Wrote %d new record(s) in %.0f s → %s", done, elapsed, results_path)
    else:
        log.info("Nothing to run — all %d examples already in %s", len(examples), results_path.name)

    if aborted:
        n_have = len(done_idx) + done
        log.error("Partial: %d / %d examples done. Rerun the same command to resume.",
                  n_have, len(examples))
        sys.exit(1)

    # Complete — score the full file and update the shared summary.
    predictions, golds, parse_ok, n_traces = _score_from_file(results_path)
    metrics = _compute_metrics(predictions, golds, parse_ok)
    metrics["model_id"] = args.model
    metrics["provider"] = args.provider
    metrics["emit_reasoning"] = args.emit_reasoning
    if use_responses:
        metrics["reasoning_effort"] = args.reasoning_effort
    if use_responses or args.emit_reasoning:
        metrics["reasoning_trace_n"] = n_traces

    summary_path = args.out_dir / "summary.json"
    summary: dict = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
    summary[f"openai_{slug}"] = metrics
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info("Summary updated: %s", summary_path)

    print()
    print(f"=== {args.provider} benchmark — {args.model} ===")
    print(f"  examples:        {metrics['n']}")
    print(f"  parse rate:      {metrics['parse_rate']*100:.1f}%")
    print(f"  action type acc: {metrics['action_type_acc']*100:.1f}%")
    print(f"  direction acc:   {metrics['direction_acc']*100:.1f}%")
    if metrics["bet_amount_median_rel_err"] is not None:
        print(f"  bet median err:  {metrics['bet_amount_median_rel_err']*100:.1f}%  "
              f"(±10%: {metrics['bet_amount_pct_within_10']*100:.1f}%, "
              f"±25%: {metrics['bet_amount_pct_within_25']*100:.1f}%)")
    if use_responses or args.emit_reasoning:
        src = "emitted prose" if args.emit_reasoning else f"API summary (effort={args.reasoning_effort})"
        print(f"  reasoning:       {src}, traces={n_traces}/{metrics['n']}")
    print(f"  gold dist: {metrics['gold_type_counts']}")
    print(f"  pred dist: {metrics['pred_type_counts']}")
    print()
    print("Run `python eval/gto_dataset_eval_analyze.py` for the full comparison table.")


if __name__ == "__main__":
    main()
