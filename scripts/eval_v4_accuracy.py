#!/usr/bin/env python3
"""Greedy-decode a saved LoRA/DoRA-merged model on a held-out test split and
report action accuracy.

Two metrics:
  * action_type accuracy: did the model pick the same action class
    (fold/call/check/bet/raise/all-in) as the gold response?
  * exact_token accuracy: same action class AND same bet/raise size?
    (Strict — most bet-size variants score 0.)

Supports two dataset shapes (auto-detected):
  * jevonmao/gtow-llama-sft-v3 tabular format (`prompt`, `response`, `street`, ...)
  * jevonmao/poker-gto-100k action_sft (`prompt`, `response`, `metadata`)

For poker-gto-100k there's no val/test split — we slice the last `--eval-frac`
of the train split (deterministic) so we're not training-and-eval'ing on the
same rows. v4-postflop wasn't trained on the solver corpus at all, so the
solver eval is pure OOD generalization regardless.

Usage:
    python scripts/eval_v4_accuracy.py \\
        --model jevonmao/llama31-8b-gtow-lora-v4-postflop \\
        --dataset jevonmao/gtow-llama-sft-v3 \\
        --split test \\
        --postflop-only \\
        --max-rows 2000
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_SYSTEM_PROMPT = (
    "You are an expert poker player. Respond with your action in "
    "<action></action> tags."
)

_ACTION_TAG = re.compile(r"<action>\s*(.*?)\s*</action>", re.I | re.S)


# ---------------------------------------------------------------------------
# Solver-prompt -> GTOW-format normalization
# ---------------------------------------------------------------------------

# Preflop summaries: solver writes "SB raised, BB called" (no amounts);
# GTOW training format uses standard 200-chip open size. Only SRP appears
# in the current solver corpus; 3BP/4BP mappings included for completeness
# in case future solver data is added.
_PREFLOP_REWRITES = {
    "Before the flop, SB raised, BB called.":
        "Before the flop, SB raise 200 chips, and BB call.",
    "Before the flop, SB raised, BB raised, SB called.":
        "Before the flop, SB raise 200 chips, BB raise 800 chips, and SB call.",
    "Before the flop, SB raised, BB raised, SB raised, BB called.":
        "Before the flop, SB raise 200 chips, BB raise 800 chips, SB raise 2200 chips, and BB call.",
}

# Excise the entire "GTO SOLVER CONTEXT:\n...range stats..." block sitting
# between the legal-actions line and the closing "Decide on an action"
# sentence. v4 was never trained to read or attend to equity/EV/range
# numbers, so leaving them in just feeds noise.
_GTO_CONTEXT_BLOCK_RE = re.compile(
    r"\n\nGTO SOLVER CONTEXT:.*?(?=\n\nDecide on an action)", re.S
)

_CLOSING_SOLVER = ("Decide on an action based on the strength of your hand and "
                   "the GTO solver context above. Do not explain your answer.")
_CLOSING_GTOW = ("Decide on an action based on the strength of your hand on "
                 "this board, your position, and actions before you. "
                 "Do not explain your answer.")

# Solver legal-actions line lists explicit discrete bet/raise sizes:
#   "Legal actions: check, bet 165, bet 375."
#   "Legal actions: fold, call, raise 1869."
#   "Legal actions: fold, call, all-in 15901."
# GTOW format collapses every bet/raise variant to "bet/raise" and follows
# with a separate "If you bet or raise, the amount must be between MIN and
# MAX chips (your stack is MAX chips)." line.
_LEGAL_LINE_RE = re.compile(r"^Legal actions: (.+?)\.$", re.M)
_STACK_LINE_RE = re.compile(r"Your current stack: (\d+) chips")
_SIZED_ACTION_RE = re.compile(r"^(bet|raise|all-in)\s+(\d+)$", re.I)


def normalize_solver_prompt(prompt: str) -> str:
    """Rewrite a solver-style prompt into the GTOW training format."""
    # 1) preflop summary -> chip-sized variant
    for src, dst in _PREFLOP_REWRITES.items():
        prompt = prompt.replace(src, dst)

    # 2) strip the GTO SOLVER CONTEXT block
    prompt = _GTO_CONTEXT_BLOCK_RE.sub("", prompt)

    # 3) closing sentence rewrite
    prompt = prompt.replace(_CLOSING_SOLVER, _CLOSING_GTOW)

    # 4) legal-actions line collapse + range-line insertion
    m = _LEGAL_LINE_RE.search(prompt)
    if m:
        actions = [a.strip() for a in m.group(1).split(",")]
        has_check = any(a == "check" for a in actions)
        has_call  = any(a == "call"  for a in actions)
        has_fold  = any(a == "fold"  for a in actions)
        bet_amts = []
        for a in actions:
            sm = _SIZED_ACTION_RE.match(a)
            if sm:
                bet_amts.append(int(sm.group(2)))

        new_classes = []
        if has_check: new_classes.append("check")
        if has_call:  new_classes.append("call")
        if has_fold:  new_classes.append("fold")
        if bet_amts:  new_classes.append("bet/raise")
        new_line = "Legal actions: " + ", ".join(new_classes) + "."

        if bet_amts:
            stack_m = _STACK_LINE_RE.search(prompt)
            stack = int(stack_m.group(1)) if stack_m else max(bet_amts)
            min_bet = min(bet_amts)
            max_bet = max(stack, max(bet_amts))
            new_line += (f"\nIf you bet or raise, the amount must be between "
                         f"{min_bet} and {max_bet} chips "
                         f"(your stack is {max_bet} chips).")

        prompt = _LEGAL_LINE_RE.sub(new_line.replace("\\", r"\\"), prompt, count=1)
    return prompt


_ALLIN_RESPONSE_RE = re.compile(r"all-in\s+(\d+)", re.I)


def normalize_solver_response(resp: str) -> str:
    """Map `all-in N` → `raise N` in the gold so v4's lack of an
    `all-in` output class isn't artificially penalized — they're the same
    bet on the model's side once the prompt's legal-actions line is
    collapsed to `bet/raise`."""
    return _ALLIN_RESPONSE_RE.sub(r"raise \1", resp)


def parse_action(text: str) -> tuple[str | None, str | None]:
    """Return (action_type, full_token). action_type is one of
    fold|call|check|bet|raise|all-in (lowercased), or None if unparseable.
    full_token is the lowercased inner string of the action tag."""
    m = _ACTION_TAG.search(text or "")
    if not m:
        # try keyword fallback on raw text
        t = (text or "").lower()
        for w in ("fold", "call", "check", "raise", "bet", "all-in", "allin"):
            if w in t:
                inner = w if w != "allin" else "all-in"
                return inner, inner
        return None, None
    inner = m.group(1).strip().lower()
    if not inner:
        return None, None
    first = inner.split()[0]
    if first == "allin":
        first = "all-in"
    return first, inner


def load_eval_dataset(dataset_id: str, split: str, postflop_only: bool,
                       eval_frac: float, max_rows: int | None):
    """Load and slice a test set. Falls back to slicing train for datasets
    without a held-out split."""
    try:
        ds = load_dataset(dataset_id, split=split)
        source = f"{dataset_id}[{split}]"
    except (ValueError, KeyError):
        # No such split. Try common alternatives, then slice train.
        for alt in ("validation", "test"):
            if alt == split:
                continue
            try:
                ds = load_dataset(dataset_id, split=alt)
                source = f"{dataset_id}[{alt} (fallback)]"
                break
            except Exception:
                ds = None
        if ds is None:
            ds = load_dataset(dataset_id, split="train")
            n = len(ds)
            cut = int(n * (1 - eval_frac))
            ds = ds.select(range(cut, n))
            source = f"{dataset_id}[train last {eval_frac*100:.0f}% = {len(ds)} rows]"
    # action_sft on poker-gto-100k has only 'train'; load_dataset(..., 'train')
    # works if no split named 'test'. Need to attempt the config form:
    try:
        # Some HF datasets need a config name (e.g. poker-gto-100k action_sft)
        _ = ds.column_names
    except AttributeError:
        ds = load_dataset(dataset_id, "action_sft", split="train")
        n = len(ds)
        cut = int(n * (1 - eval_frac))
        ds = ds.select(range(cut, n))
        source = f"{dataset_id}[action_sft, train last {eval_frac*100:.0f}% = {len(ds)} rows]"

    if postflop_only and "street" in ds.column_names:
        before = len(ds)
        ds = ds.filter(lambda r: r["street"] != "preflop")
        print(f"  postflop-only filter: {before} -> {len(ds)}")
    if max_rows and len(ds) > max_rows:
        ds = ds.shuffle(seed=0).select(range(max_rows))
        print(f"  random subsample to max_rows={max_rows}")
    return ds, source


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True,
                   help="HF model id or local path (e.g. jevonmao/llama31-8b-gtow-lora-v4-postflop).")
    p.add_argument("--dataset", required=True,
                   help="HF dataset id (e.g. jevonmao/gtow-llama-sft-v3 or jevonmao/poker-gto-100k).")
    p.add_argument("--config", default=None,
                   help="Optional dataset config name (e.g. action_sft for poker-gto-100k).")
    p.add_argument("--split", default="test",
                   help="Split to eval on (default test); falls back to slicing train if absent.")
    p.add_argument("--eval-frac", type=float, default=0.05,
                   help="When no held-out split exists, eval on this trailing fraction of train.")
    p.add_argument("--postflop-only", action="store_true",
                   help="Drop preflop rows (only meaningful for the tabular GTOW dataset).")
    p.add_argument("--max-rows", type=int, default=2000,
                   help="Cap eval-set size for time budget; random shuffle then take first N.")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--no-8bit", action="store_true",
                   help="Load model in bf16 instead of 8-bit (uses ~2x VRAM).")
    p.add_argument("--out", type=Path, default=None,
                   help="Optional path to write per-row predictions as JSONL.")
    p.add_argument("--normalize-solver", action="store_true",
                   help="Rewrite solver-style prompts into GTOW training format "
                        "(amounts in preflop summary, drop GTO SOLVER CONTEXT, "
                        "collapse explicit bet sizes to 'bet/raise' + range "
                        "line). Also maps 'all-in N' -> 'raise N' in the gold.")
    args = p.parse_args()

    # Override loading when a config is requested.
    if args.config:
        ds = load_dataset(args.dataset, args.config, split=args.split, ignore_verifications=True) \
             if False else None  # avoid old kwarg
        try:
            ds = load_dataset(args.dataset, args.config, split=args.split)
            source = f"{args.dataset}[{args.config}/{args.split}]"
        except (ValueError, KeyError):
            ds = load_dataset(args.dataset, args.config, split="train")
            n = len(ds); cut = int(n * (1 - args.eval_frac))
            ds = ds.select(range(cut, n))
            source = f"{args.dataset}[{args.config}/train last {args.eval_frac*100:.0f}% = {len(ds)} rows]"
        if args.postflop_only and "street" in ds.column_names:
            before = len(ds); ds = ds.filter(lambda r: r["street"] != "preflop")
            print(f"  postflop-only filter: {before} -> {len(ds)}")
        if args.max_rows and len(ds) > args.max_rows:
            ds = ds.shuffle(seed=0).select(range(args.max_rows))
            print(f"  random subsample to max_rows={args.max_rows}")
    else:
        ds, source = load_eval_dataset(
            args.dataset, args.split, args.postflop_only,
            args.eval_frac, args.max_rows,
        )

    print(f"\nEvaluating model:  {args.model}")
    print(f"On dataset:        {source}")
    print(f"Rows:              {len(ds)}\n")

    print("Loading tokenizer + model...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # critical for batched generation

    if args.no_8bit:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map={"": 0})
    model.eval()
    print("  model loaded.\n")

    def _generate_batch(prompts: list[str]) -> list[str]:
        msgs = [[{"role": "system", "content": _SYSTEM_PROMPT},
                 {"role": "user", "content": p}] for p in prompts]
        inputs = tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, padding=True, truncation=True, max_length=2048,
        ).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=False, pad_token_id=tok.eos_token_id,
            )
        prompt_lens = inputs["input_ids"].shape[1]
        texts = [tok.decode(out[i][prompt_lens:], skip_special_tokens=True)
                 for i in range(len(prompts))]
        return texts

    # Inference + accuracy
    n_total = 0
    n_type_correct = 0
    n_exact_correct = 0
    n_parsed = 0
    n_unparsed = 0
    by_street_total: Counter = Counter()
    by_street_type_correct: Counter = Counter()
    by_gold_type: Counter = Counter()
    confusion: Counter = Counter()  # (gold_type, pred_type)

    writer = open(args.out, "w") if args.out else None

    for start in range(0, len(ds), args.batch_size):
        batch = ds.select(range(start, min(start + args.batch_size, len(ds))))
        if args.normalize_solver:
            prompts = [normalize_solver_prompt(r["prompt"]) for r in batch]
            golds = [normalize_solver_response(r["response"]) for r in batch]
        else:
            prompts = [r["prompt"] for r in batch]
            golds = [r["response"] for r in batch]
        try:
            preds = _generate_batch(prompts)
        except Exception as exc:
            print(f"[skip batch {start}: {exc}]", file=sys.stderr)
            continue

        for r, pred, gold in zip(batch, preds, golds):
            n_total += 1
            gold_type, gold_token = parse_action(gold)
            pred_type, pred_token = parse_action(pred)
            if pred_type is None:
                n_unparsed += 1
            else:
                n_parsed += 1
            if gold_type and pred_type and gold_type == pred_type:
                n_type_correct += 1
            if gold_token and pred_token and gold_token == pred_token:
                n_exact_correct += 1
            street = r.get("street") or (r.get("metadata") or {}).get("street") or "?"
            by_street_total[street] += 1
            if gold_type and pred_type and gold_type == pred_type:
                by_street_type_correct[street] += 1
            by_gold_type[gold_type or "?"] += 1
            confusion[(gold_type or "?", pred_type or "?")] += 1

            if writer:
                writer.write(json.dumps({
                    "gold": gold, "pred": pred,
                    "gold_type": gold_type, "pred_type": pred_type,
                    "type_match": gold_type == pred_type,
                    "exact_match": gold_token == pred_token,
                    "street": street,
                }) + "\n")

        if (start // args.batch_size + 1) % 10 == 0:
            cur = (start + len(batch))
            acc = n_type_correct / n_total if n_total else 0
            print(f"  [{cur:>5}/{len(ds)}]  running action_type acc = {acc:.3f}", flush=True)

    if writer:
        writer.close()

    print("\n" + "=" * 60)
    print(f"EVAL RESULTS — {args.model}  on  {source}")
    print("=" * 60)
    print(f"  total rows               : {n_total}")
    print(f"  unparseable predictions  : {n_unparsed} ({100*n_unparsed/max(n_total,1):.1f}%)")
    print(f"  action_type accuracy     : {n_type_correct/n_total:.4f}  ({n_type_correct}/{n_total})")
    print(f"  exact-token accuracy     : {n_exact_correct/n_total:.4f}  ({n_exact_correct}/{n_total})")
    print()
    print("By street:")
    for st, total in sorted(by_street_total.items()):
        correct = by_street_type_correct[st]
        print(f"  {st:8s}  {correct}/{total}  = {correct/total:.4f}")
    print()
    print("Gold action distribution:")
    for k, v in by_gold_type.most_common():
        print(f"  {k:10s}  {v}  ({100*v/n_total:.1f}%)")
    print()
    print("Confusion matrix (gold -> predicted):")
    golds = sorted({g for g, _ in confusion.keys()})
    preds = sorted({p for _, p in confusion.keys()})
    header = "gold\\pred"
    print(f"  {header:12s}" + "".join(f"{p:>10s}" for p in preds))
    for g in golds:
        row = [f"{confusion.get((g, p), 0):>10d}" for p in preds]
        print(f"  {g:12s}" + "".join(row))


if __name__ == "__main__":
    main()
