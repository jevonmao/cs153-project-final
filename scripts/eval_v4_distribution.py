#!/usr/bin/env python3
"""Distribution-match eval: for each row, score the model's softmax over the
5 action classes (check/call/fold/bet/raise) via forced decoding of each
candidate completion, then report distribution-aware metrics:

    top-1 accuracy       (= argmax accuracy from eval_v4_accuracy.py)
    top-2 accuracy       (gold in model's top-2 picks)
    top-3 accuracy
    mean P(gold class)   (calibration on the right answer)
    mean entropy         (calibration spread; ln(5)=1.61 is max)

For mixed-strategy spots, top-1 accuracy is bounded below 100% because
greedy decoding picks the modal arm while gold is one sample from the mix.
P(gold) and top-2 reveal whether the model has learned the underlying
distribution, not just whether it argmax-matches.

Usage:
    python scripts/eval_v4_distribution.py \\
        --model jevonmao/llama31-8b-gtow-lora-v4-postflop \\
        --dataset jevonmao/gtow-llama-sft-v3 --split test --postflop-only \\
        --max-rows 1000
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_SYSTEM = (
    "You are an expert poker player. Respond with your action in "
    "<action></action> tags."
)

# Candidate completions for each action class. The bet/raise/all-in
# candidates use a placeholder size (100) — we only care about the
# class-discriminating tokens, not the size suffix.
_CLASSES = {
    "check": "<action>check</action>",
    "call":  "<action>call</action>",
    "fold":  "<action>fold</action>",
    "bet":   "<action>bet 100</action>",
    "raise": "<action>raise 100</action>",
}

_ACTION_TAG = re.compile(r"<action>\s*(.*?)\s*</action>", re.I | re.S)


def gold_class(resp: str) -> str | None:
    m = _ACTION_TAG.search(resp or "")
    if not m:
        return None
    inner = m.group(1).strip().lower()
    if not inner:
        return None
    first = inner.split()[0]
    if first in ("allin", "all-in"):
        first = "raise"  # treat all-in as raise class
    return first if first in _CLASSES else None


@torch.no_grad()
def score_one_prompt(prompt: str, model, tok, classes: dict) -> dict:
    """Forward-pass each of the N candidate completions; return softmax
    distribution over classes."""
    msgs = [{"role": "system", "content": _SYSTEM},
            {"role": "user", "content": prompt}]
    prompt_text = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=False,
    )
    # Tokenize prompt alone to find where completion starts.
    prompt_ids = tok(prompt_text, return_tensors="pt",
                     add_special_tokens=False).input_ids[0]
    n_prompt = len(prompt_ids)

    log_probs = {}
    for name, completion in classes.items():
        full = prompt_text + completion
        enc = tok(full, return_tensors="pt",
                  truncation=True, max_length=2048,
                  add_special_tokens=False).to("cuda")
        out = model(**enc)
        # logits[i] predicts token at position i+1; for completion tokens
        # input_ids[n_prompt:], the predicting logits are
        # logits[n_prompt-1 : full_len-1].
        n_full = enc.input_ids.shape[1]
        if n_full <= n_prompt:
            log_probs[name] = float("-inf")
            continue
        comp_ids = enc.input_ids[0, n_prompt:n_full]
        comp_logits = out.logits[0, n_prompt - 1:n_full - 1, :]
        lsm = F.log_softmax(comp_logits, dim=-1)
        lp = lsm[torch.arange(len(comp_ids)), comp_ids].sum().item()
        log_probs[name] = lp

    keys = list(log_probs.keys())
    vals = torch.tensor([log_probs[k] for k in keys])
    probs = F.softmax(vals, dim=0).numpy()
    return dict(zip(keys, probs.tolist()))


def _load_eval_set(args):
    if args.config:
        try:
            ds = load_dataset(args.dataset, args.config, split=args.split)
            source = f"{args.dataset}[{args.config}/{args.split}]"
        except (ValueError, KeyError):
            ds = load_dataset(args.dataset, args.config, split="train")
            cut = int(len(ds) * (1 - args.eval_frac))
            ds = ds.select(range(cut, len(ds)))
            source = f"{args.dataset}[{args.config}/train last {args.eval_frac*100:.0f}%]"
    else:
        try:
            ds = load_dataset(args.dataset, split=args.split)
            source = f"{args.dataset}[{args.split}]"
        except (ValueError, KeyError):
            ds = load_dataset(args.dataset, split="train")
            cut = int(len(ds) * (1 - args.eval_frac))
            ds = ds.select(range(cut, len(ds)))
            source = f"{args.dataset}[train last {args.eval_frac*100:.0f}%]"
    if args.postflop_only and "street" in ds.column_names:
        before = len(ds)
        ds = ds.filter(lambda r: r["street"] != "preflop")
        print(f"  postflop-only filter: {before} -> {len(ds)}")
    if args.max_rows and len(ds) > args.max_rows:
        ds = ds.shuffle(seed=0).select(range(args.max_rows))
        print(f"  random subsample to max_rows={args.max_rows}")
    return ds, source


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--eval-frac", type=float, default=0.05)
    ap.add_argument("--postflop-only", action="store_true")
    ap.add_argument("--max-rows", type=int, default=1000)
    ap.add_argument("--normalize-solver", action="store_true")
    ap.add_argument("--no-8bit", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    ds, source = _load_eval_set(args)
    print(f"\nEvaluating distribution match:")
    print(f"  model:   {args.model}")
    print(f"  dataset: {source}")
    print(f"  rows:    {len(ds)}\n")

    if args.normalize_solver:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from eval_v4_accuracy import normalize_solver_prompt, normalize_solver_response

    print("Loading model...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.no_8bit:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map={"": 0})
    model.eval()
    print("  loaded.\n")

    sum_prob_on_gold = 0.0
    sum_entropy = 0.0
    top1 = top2 = top3 = 0
    n_total = 0
    confusion: Counter = Counter()
    n_by_street: Counter = Counter()
    correct_by_street: Counter = Counter()
    prob_by_gold_class: dict[str, list[float]] = {k: [] for k in _CLASSES}

    writer = open(args.out, "w") if args.out else None
    for i in range(len(ds)):
        r = ds[i]
        prompt = r["prompt"]
        gold = r["response"]
        if args.normalize_solver:
            prompt = normalize_solver_prompt(prompt)
            gold = normalize_solver_response(gold)
        gc = gold_class(gold)
        if not gc:
            continue
        try:
            dist = score_one_prompt(prompt, model, tok, _CLASSES)
        except Exception as e:
            print(f"  [skip row {i}: {e}]", file=sys.stderr)
            continue

        n_total += 1
        sum_prob_on_gold += dist[gc]
        prob_by_gold_class[gc].append(dist[gc])
        ps = np.array(list(dist.values()))
        ent = float(-(ps * np.log(np.clip(ps, 1e-10, 1.0))).sum())
        sum_entropy += ent
        ranked = sorted(dist.items(), key=lambda kv: -kv[1])
        ranked_classes = [k for k, _ in ranked]
        if ranked_classes[0] == gc:
            top1 += 1
        if gc in ranked_classes[:2]:
            top2 += 1
        if gc in ranked_classes[:3]:
            top3 += 1
        confusion[(gc, ranked_classes[0])] += 1
        street = r.get("street") or (r.get("metadata") or {}).get("street") or "?"
        n_by_street[street] += 1
        if ranked_classes[0] == gc:
            correct_by_street[street] += 1

        if writer:
            writer.write(json.dumps({
                "gold_class": gc, "dist": dist, "street": street,
                "top1_pred": ranked_classes[0],
            }) + "\n")

        if (i + 1) % 50 == 0:
            print(f"  [{i+1:>5}/{len(ds)}]  top1={top1/n_total:.3f}  "
                  f"top2={top2/n_total:.3f}  prob_on_gold={sum_prob_on_gold/n_total:.3f}  "
                  f"ent={sum_entropy/n_total:.3f}", flush=True)
    if writer:
        writer.close()

    print("\n" + "=" * 60)
    print(f"DISTRIBUTION EVAL — {args.model}")
    print(f"on  {source}")
    print("=" * 60)
    print(f"  rows scored               : {n_total}")
    print(f"  top-1 accuracy            : {top1/n_total:.4f}")
    print(f"  top-2 accuracy            : {top2/n_total:.4f}")
    print(f"  top-3 accuracy            : {top3/n_total:.4f}")
    print(f"  mean P(gold class)        : {sum_prob_on_gold/n_total:.4f}")
    print(f"  mean entropy of model dist: {sum_entropy/n_total:.4f}  (max ln(5)={np.log(5):.3f})")
    print()
    print("By street (top-1):")
    for st in sorted(n_by_street):
        tot = n_by_street[st]
        corr = correct_by_street[st]
        print(f"  {st:8s}  {corr}/{tot}  = {corr/tot:.4f}")
    print()
    print("Mean P(gold class), by gold class:")
    for k in sorted(prob_by_gold_class):
        ps = prob_by_gold_class[k]
        if not ps:
            print(f"  {k:8s}  n=0")
        else:
            print(f"  {k:8s}  n={len(ps):>4}  mean P(gold)={np.mean(ps):.4f}  median={np.median(ps):.4f}")
    print()
    print("Confusion (gold -> top1 pred):")
    cls = sorted(_CLASSES.keys())
    header = "gold\\pred"
    print(f"  {header:10s}" + "".join(f"{p:>10s}" for p in cls))
    for g in cls:
        row = [f"{confusion.get((g, p), 0):>10d}" for p in cls]
        print(f"  {g:10s}" + "".join(row))


if __name__ == "__main__":
    main()
