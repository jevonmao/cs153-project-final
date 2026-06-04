#!/usr/bin/env python3
"""Evaluate three models on the held-out GTO Wizard test set and compare.

Models
------
  ours        : our fine-tune  (default: jevonmao/llama31-8b-gtow-lora-v2,
                                override with --ftmodel path/or/hub-id)
  base        : meta-llama/Meta-Llama-3.1-8B-Instruct
  pokerbench  : YiPz/llama3-8b-pokerbench-sft

Test set
--------
  researcher-api-client/src/data/training_v3/test.jsonl  (ShareGPT format,
  ~3200 examples, 10% of the v3 dataset, split by hand_id).

Each example has a "gpt" turn whose value is `<action>{nl_action}</action>`.
The script feeds the system + human turns to each model and compares its
generated action against the gold label.

Metrics
-------
  action_type_acc   : exact action-type match (fold/call/check/bet/raise)
  direction_acc     : binary — aggressive (bet/raise) vs passive (check/call/fold)
  parse_rate        : % of outputs containing a parseable <action> tag
  bet_amount_err    : median absolute relative error on bet/raise amounts
  breakdown by street and by position

Usage
-----
  conda activate pokerLLM
  cd cs153-project

  # All three models, full test set (~25 min/model on a single GPU):
  python eval/gto_dataset_eval_local_models.py

  # Quick smoke (100 examples, our model only):
  python eval/gto_dataset_eval_local_models.py --models ours --limit 100

  # Use a local merged checkpoint instead of the HF Hub:
  python eval/gto_dataset_eval_local_models.py --ftmodel /home/jevon/sft-v2-full/merged

  # Reduce batch size if VRAM is tight:
  python eval/gto_dataset_eval_local_models.py --batch-size 4

  # Re-analyze saved results without re-running inference:
  python eval/gto_dataset_eval_analyze.py
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gto_dataset_eval_local_models")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TEST_FILE = _REPO_ROOT / "researcher-api-client" / "src" / "data" / "training_v3" / "test.jsonl"
_DEFAULT_OUT_DIR = _REPO_ROOT / "eval" / "results"

_MODELS: dict[str, str] = {
    "ours":        "jevonmao/llama31-8b-gtow-lora-v2",
    "base":        "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "pokerbench":  "YiPz/llama3-8b-pokerbench-sft",
}

_ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)
# Accept an optional "to"/"by" so natural phrasings ("raise to 400", "bet by
# 250") parse the same as the trained "raise 400" form — matches the leniency
# of parse_action_input() in prompt_formatter.py. Keeps the comparison fair to
# models not trained on this dataset's exact action wording.
_BET_RE    = re.compile(r"^(?:bet|raise)(?:\s+(?:by|to))?\s+(\d+(?:\.\d+)?)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Action parsing helpers
# ---------------------------------------------------------------------------

def _extract_action_text(generated: str) -> str | None:
    """Pull text out of <action>…</action>; return None if tag absent."""
    m = _ACTION_RE.search(generated)
    if m:
        return m.group(1).strip()
    # Fallback: try any XML-style tag
    m2 = re.search(r"<(\w+)>\s*(.*?)\s*</\1>", generated, re.IGNORECASE | re.DOTALL)
    if m2:
        return m2.group(2).strip()
    return None


class ParsedAction(NamedTuple):
    action_type: str          # fold / call / check / bet / raise / unknown
    amount: float | None      # chips, for bet/raise
    raw: str                  # text extracted from <action> tag


def _parse_action(text: str | None) -> ParsedAction:
    """Parse an action string like 'raise 1650' or 'check' into components."""
    if text is None:
        return ParsedAction("unknown", None, "")
    t = text.strip().lower()
    if t in ("fold", "f"):
        return ParsedAction("fold", None, text)
    if t in ("call", "c"):
        return ParsedAction("call", None, text)
    if t in ("check", "x", "k"):
        return ParsedAction("check", None, text)
    if t in ("all in", "allin", "all-in", "shove"):
        return ParsedAction("raise", None, text)
    m = _BET_RE.match(t)
    if m:
        action_type = "raise" if t.startswith("raise") else "bet"
        return ParsedAction(action_type, float(m.group(1)), text)
    return ParsedAction("unknown", None, text)


def _direction(action_type: str) -> str:
    """Coarsen to aggressive / passive / fold."""
    if action_type in ("bet", "raise"):
        return "aggressive"
    if action_type in ("check", "call"):
        return "passive"
    if action_type == "fold":
        return "fold"
    return "unknown"


# ---------------------------------------------------------------------------
# Test set loading
# ---------------------------------------------------------------------------

# Matches the sft-mix-v1 training distribution (see scripts/build_sft_mix.py
# and gtowizard_live_play_local_model.py). For CoT mode, the suffix is
# appended to the system turn so the model knows to reason before <action>.
_COT_SUFFIX = (
    "\n\nReason explicitly about the spot before answering; produce your "
    "final move inside <action>...</action>."
)


def _load_test_set(path: Path, limit: int | None, cot_mode: bool = False) -> list[dict]:
    """Load ShareGPT-format JSONL; extract prompt messages + gold action."""
    examples: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            convs = obj["conversations"]
            system = next((c["value"] for c in convs if c["from"] == "system"), "")
            if cot_mode:
                system = system + _COT_SUFFIX
            human  = next((c["value"] for c in convs if c["from"] == "human"),  "")
            gold   = next((c["value"] for c in convs if c["from"] == "gpt"),    "")

            gold_text   = _extract_action_text(gold)
            gold_parsed = _parse_action(gold_text)

            # Pull street from the human prompt ("make a move on the flop" etc.)
            street = "preflop"
            for s in ("flop", "turn", "river"):
                if f"on the {s}" in human.lower():
                    street = s
                    break

            # Pull position from the human prompt
            position = "unknown"
            for pos in ("BB", "SB"):
                if f"your position is {pos}" in human:
                    position = pos
                    break

            examples.append({
                "messages": [
                    {"role": "system",    "content": system},
                    {"role": "user",      "content": human},
                ],
                "gold_raw":    gold,
                "gold_text":   gold_text,
                "gold_parsed": gold_parsed,
                "street":      street,
                "position":    position,
            })
            if limit and len(examples) >= limit:
                break
    return examples


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _load_model(model_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log.info("Loading tokenizer + model: %s", model_id)
    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    except ValueError as exc:
        # Models saved by newer transformers may carry tokenizer_class fields
        # (e.g. "TokenizersBackend") that our pinned 4.45.x doesn't know.
        # All Llama-3.1 LoRA finetunes share the same tokenizer with the base,
        # so fall back to that.
        if "TokenizersBackend" in str(exc) or "does not exist" in str(exc):
            log.warning("Tokenizer load failed for %s (%s); falling back to "
                        "meta-llama/Meta-Llama-3.1-8B-Instruct tokenizer",
                        model_id, exc)
            tokenizer = AutoTokenizer.from_pretrained(
                "meta-llama/Meta-Llama-3.1-8B-Instruct"
            )
        else:
            raise
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    log.info("Model loaded in %.1f s", time.perf_counter() - t0)
    return tokenizer, model


def _unload_model(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_inference(
    tokenizer,
    model,
    examples: list[dict],
    batch_size: int,
    max_new_tokens: int,
    results_path: Path | None = None,
) -> list[str]:
    """Return list of raw generated strings, one per example.

    If ``results_path`` is provided, each batch's per-example records are
    appended to that JSONL immediately after generation (crash-safe) and the
    function skips any examples whose ``ex_idx`` already appears in the file
    (resume-safe). Records are minimal here (just ``ex_idx`` + ``generated``);
    the caller is responsible for parsing.
    """
    n_total = len(examples)
    generated_by_idx: dict[int, str] = {}

    if results_path is not None and results_path.exists():
        with open(results_path) as fin:
            for line in fin:
                try:
                    r = json.loads(line)
                    if "ex_idx" in r and "generated" in r:
                        generated_by_idx[r["ex_idx"]] = r["generated"]
                except Exception:
                    pass
        if generated_by_idx:
            log.info("  resume: %d already generated, %d remaining",
                     len(generated_by_idx), n_total - len(generated_by_idx))

    todo: list[tuple[int, dict]] = [
        (i, ex) for i, ex in enumerate(examples) if i not in generated_by_idx
    ]
    device = next(model.parameters()).device

    out_f = open(results_path, "a", buffering=1) if results_path is not None else None
    try:
        for start in range(0, len(todo), batch_size):
            batch_pairs = todo[start : start + batch_size]
            batch_indices = [p[0] for p in batch_pairs]
            batch = [p[1] for p in batch_pairs]
            log.info("  batch %d–%d / %d (todo=%d, total=%d)",
                     start + 1, min(start + batch_size, len(todo)),
                     len(todo), len(todo), n_total)

            prompts = [
                tokenizer.apply_chat_template(
                    ex["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for ex in batch
            ]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)

            input_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                outputs = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )

            for ex_idx, out_ids in zip(batch_indices, outputs):
                generated = tokenizer.decode(out_ids[input_len:], skip_special_tokens=True)
                generated_by_idx[ex_idx] = generated
                if out_f is not None:
                    out_f.write(json.dumps({"ex_idx": ex_idx, "generated": generated}) + "\n")
            if out_f is not None:
                out_f.flush()
    finally:
        if out_f is not None:
            out_f.close()

    return [generated_by_idx[i] for i in range(n_total)]


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def _compute_metrics(predictions: list[ParsedAction], gold: list[ParsedAction], parse_rates: list[bool]) -> dict:
    """Aggregate metrics across all examples."""
    n = len(predictions)
    assert n == len(gold) == len(parse_rates)

    by_street: dict[str, dict] = defaultdict(lambda: {"correct_type": 0, "correct_dir": 0, "total": 0})
    by_position: dict[str, dict] = defaultdict(lambda: {"correct_type": 0, "correct_dir": 0, "total": 0})

    type_correct = 0
    dir_correct  = 0
    parsed       = sum(parse_rates)
    bet_errors: list[float] = []

    for pred, g in zip(predictions, gold):
        type_match = (pred.action_type == g.action_type)
        dir_match  = (_direction(pred.action_type) == _direction(g.action_type))
        if type_match:
            type_correct += 1
        if dir_match:
            dir_correct += 1
        # Bet amount error (when gold IS a bet/raise AND model also predicted bet/raise)
        if g.action_type in ("bet", "raise") and pred.action_type in ("bet", "raise"):
            if g.amount and pred.amount:
                rel_err = abs(pred.amount - g.amount) / g.amount
                bet_errors.append(rel_err)

    gold_type_counts: dict[str, int] = defaultdict(int)
    pred_type_counts: dict[str, int] = defaultdict(int)
    for p, g in zip(predictions, gold):
        gold_type_counts[g.action_type]  += 1
        pred_type_counts[p.action_type]  += 1

    return {
        "n":                 n,
        "parse_rate":        round(parsed / n, 4),
        "action_type_acc":   round(type_correct / n, 4),
        "direction_acc":     round(dir_correct / n, 4),
        "gold_type_counts":  dict(gold_type_counts),
        "pred_type_counts":  dict(pred_type_counts),
        "bet_amount_n":      len(bet_errors),
        "bet_amount_median_rel_err": round(float(_median(bet_errors)), 4) if bet_errors else None,
        "bet_amount_pct_within_10": round(sum(1 for e in bet_errors if e <= 0.10) / len(bet_errors), 4) if bet_errors else None,
        "bet_amount_pct_within_25": round(sum(1 for e in bet_errors if e <= 0.25) / len(bet_errors), 4) if bet_errors else None,
    }


def _median(vals: list[float]) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


# ---------------------------------------------------------------------------
# Per-model run
# ---------------------------------------------------------------------------

def _run_model(
    model_key: str,
    model_id: str,
    examples: list[dict],
    out_dir: Path,
    batch_size: int,
    max_new_tokens: int,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"{model_key}.jsonl"
    inference_jsonl = out_dir / f"{model_key}.inference.jsonl"

    tokenizer, model = _load_model(model_id)
    t0 = time.perf_counter()
    generated_texts = _run_inference(
        tokenizer, model, examples, batch_size, max_new_tokens,
        results_path=inference_jsonl,
    )
    elapsed = time.perf_counter() - t0
    log.info("Inference done in %.1f s (%.2f s/example)", elapsed, elapsed / len(examples))
    _unload_model(model)

    predictions: list[ParsedAction] = []
    gold_list:   list[ParsedAction] = []
    parse_rates: list[bool]         = []

    with open(results_path, "w") as f:
        for ex, generated in zip(examples, generated_texts):
            action_text = _extract_action_text(generated)
            pred_parsed = _parse_action(action_text)
            gold_parsed = ex["gold_parsed"]

            predictions.append(pred_parsed)
            gold_list.append(gold_parsed)
            parse_rates.append(action_text is not None)

            record = {
                "street":         ex["street"],
                "position":       ex["position"],
                "gold_raw":       ex["gold_raw"],
                "gold_type":      gold_parsed.action_type,
                "gold_amount":    gold_parsed.amount,
                "generated":      generated,
                "pred_text":      action_text,
                "pred_type":      pred_parsed.action_type,
                "pred_amount":    pred_parsed.amount,
                "type_correct":   pred_parsed.action_type == gold_parsed.action_type,
                "dir_correct":    _direction(pred_parsed.action_type) == _direction(gold_parsed.action_type),
            }
            f.write(json.dumps(record) + "\n")

    log.info("Predictions saved to %s", results_path)

    metrics = _compute_metrics(predictions, gold_list, parse_rates)
    metrics["model_id"]     = model_id
    metrics["inference_s"]  = round(elapsed, 1)
    return metrics


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def _print_table(all_metrics: dict[str, dict]) -> None:
    cols = [
        ("model",            "Model",              24),
        ("parse_rate",       "Parse%",              8),
        ("action_type_acc",  "Type Acc",            9),
        ("direction_acc",    "Dir Acc",             8),
        ("bet_amount_median_rel_err", "Bet Err", 8),
        ("bet_amount_pct_within_10", "±10%",      7),
        ("bet_amount_pct_within_25", "±25%",      7),
    ]
    header = "  ".join(f"{label:<{w}}" for _, label, w in cols)
    sep    = "  ".join("-" * w for _, _, w in cols)
    print()
    print("=== Model Comparison — GTO Wizard Test Set ===")
    print(header)
    print(sep)
    for key, m in all_metrics.items():
        row_vals = {
            "model":            key,
            "parse_rate":       f"{m['parse_rate']*100:.1f}%",
            "action_type_acc":  f"{m['action_type_acc']*100:.1f}%",
            "direction_acc":    f"{m['direction_acc']*100:.1f}%",
            "bet_amount_median_rel_err": (
                f"{m['bet_amount_median_rel_err']*100:.1f}%" if m["bet_amount_median_rel_err"] is not None else "—"
            ),
            "bet_amount_pct_within_10": (
                f"{m['bet_amount_pct_within_10']*100:.1f}%" if m["bet_amount_pct_within_10"] is not None else "—"
            ),
            "bet_amount_pct_within_25": (
                f"{m['bet_amount_pct_within_25']*100:.1f}%" if m["bet_amount_pct_within_25"] is not None else "—"
            ),
        }
        row = "  ".join(f"{row_vals[k]:<{w}}" for k, _, w in cols)
        print(row)
    print()

    # Per-model breakdown
    for key, m in all_metrics.items():
        print(f"--- {key} ({m['model_id']}) ---")
        print(f"  Gold action distribution:  {m['gold_type_counts']}")
        print(f"  Pred action distribution:  {m['pred_type_counts']}")
        print(f"  Bet/raise examples evaluated: {m['bet_amount_n']}")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models",
        default="all",
        help="Comma-separated subset of: ours,base,pokerbench  (default: all)",
    )
    p.add_argument(
        "--ftmodel",
        default=_MODELS["ours"],
        help="HF hub ID or local path for the fine-tuned model",
    )
    p.add_argument(
        "--test-file",
        type=Path,
        default=_DEFAULT_TEST_FILE,
        help="Path to test.jsonl (ShareGPT format)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_DEFAULT_OUT_DIR,
        help="Directory for per-model result JSONL + summary JSON",
    )
    p.add_argument("--batch-size",     type=int, default=8,   help="Inference batch size")
    p.add_argument("--max-new-tokens", type=int, default=40,  help="Max tokens to generate")
    p.add_argument("--limit",          type=int, default=None, help="Limit test examples (for smoke runs)")
    p.add_argument(
        "--mode",
        choices=("direct", "cot"),
        default="direct",
        help="System-prompt mode. direct (default) uses the system turn as "
             "stored in the test JSONL. cot appends the reasoning suffix that "
             "matches the sft-mix-v1 CoT training distribution; the model is "
             "expected to produce reasoning then <action>...</action>.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if not args.test_file.exists():
        sys.exit(f"Test file not found: {args.test_file}")

    # Determine which models to run
    if args.models.strip().lower() == "all":
        model_keys = list(_MODELS.keys())
    else:
        model_keys = [k.strip() for k in args.models.split(",")]
        for k in model_keys:
            if k not in _MODELS:
                sys.exit(f"Unknown model key '{k}'. Choose from: {list(_MODELS)}")

    # Override fine-tune model path if provided
    model_registry = dict(_MODELS)
    model_registry["ours"] = args.ftmodel

    log.info("Loading test set from %s", args.test_file)
    examples = _load_test_set(args.test_file, args.limit, cot_mode=(args.mode == "cot"))
    log.info("Mode: %s (max_new_tokens=%d)", args.mode, args.max_new_tokens)
    log.info("  %d examples loaded", len(examples))

    all_metrics: dict[str, dict] = {}
    for key in model_keys:
        model_id = model_registry[key]
        log.info("=== Running model: %s (%s) ===", key, model_id)
        metrics = _run_model(key, model_id, examples, args.out_dir, args.batch_size, args.max_new_tokens)
        all_metrics[key] = metrics

    # Save summary
    summary_path = args.out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    log.info("Summary saved to %s", summary_path)

    _print_table(all_metrics)


if __name__ == "__main__":
    main()
