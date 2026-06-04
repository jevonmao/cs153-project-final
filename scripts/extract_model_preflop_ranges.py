#!/usr/bin/env python3
"""Extract the v4 model's *implicit* preflop ranges by multi-pass sampling.

The v4-postflop 8B was trained postflop-only and plays preflop at ~20.7%
unaided. This samples its native `<action>` output many times per hand (no
tool, no few-shot) to recover the full action distribution it would play at
each of the 169 hand classes, for each of the 5 preflop spots.

Self-contained on purpose (only torch + transformers): the 5 spot template
prompts and the English card-word maps are embedded, so this single file ships
to the cluster and runs as a SLURM-array shard. It writes a partial JSON of
per-cell action frequencies; `scripts/plot_model_ranges.py` merges shards and
plots side-by-side against the GTO chart (locally, where matplotlib lives).

Usage (one cluster array shard):
    python scripts/extract_model_preflop_ranges.py \
        --model jevonmao/llama31-8b-gtow-lora-v4-postflop \
        --samples 20 --temperature 1.0 \
        --num-shards 10 --shard-id $SLURM_ARRAY_TASK_ID \
        --out logs/eval/range_charts_model/partial_${SLURM_ARRAY_TASK_ID}.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_SYSTEM = ("You are an expert poker player. Respond with your action in "
           "<action></action> tags.")
_ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.S | re.I)

_RANKS = "AKQJT98765432"
_SUITS = "cdhs"
_RANK_WORD = {"A": "Ace", "K": "King", "Q": "Queen", "J": "Jack", "T": "Ten",
              "9": "Nine", "8": "Eight", "7": "Seven", "6": "Six", "5": "Five",
              "4": "Four", "3": "Three", "2": "Two"}
_SUIT_WORD = {"c": "Club", "d": "Diamond", "h": "Heart", "s": "Spade"}

_SPOTS = ("SB_FIRST_ACTION", "BB_VS_SB_RAISE", "SB_VS_BB_3BET",
          "BB_VS_SB_4BET", "BB_VS_SB_LIMP")

# Template prompts captured verbatim from training_v4 (one per spot). The
# holding placeholder `__HOLDING__` is substituted per hand class; everything
# else (pot/stack/legal/bet-range, the facing line) is kept faithful.
_TEMPLATES = {
    "SB_FIRST_ACTION": (
        "You are a specialist in playing Heads Up No Limit Texas Holdem. The following will be a game scenario and you need to make the optimal decision.\n\n"
        "Here is a game summary:\n\n"
        "The small blind is 50 chips and the big blind is 100 chips. Everyone started with 20000 chips.\n"
        "The player positions involved in this game are SB, BB.\n"
        "In this hand, your position is SB, and your holding is [__HOLDING__].\n\n\n"
        "Now it is your turn to make a move before the flop.\n"
        "To remind you, the current pot size is 150 chips, and your holding is [__HOLDING__].\n"
        "Your current stack: 19950 chips.\n"
        "Legal actions: call, fold, bet/raise.\n"
        "If you bet or raise, the amount must be between 200 and 19950 chips (your stack is 19950 chips).\n\n"
        "Decide on an action based on the strength of your hand on this board, your position, and actions before you. Do not explain your answer.\n"
        "Your optimal action is:"
    ),
    "BB_VS_SB_RAISE": (
        "You are a specialist in playing Heads Up No Limit Texas Holdem. The following will be a game scenario and you need to make the optimal decision.\n\n"
        "Here is a game summary:\n\n"
        "The small blind is 50 chips and the big blind is 100 chips. Everyone started with 20000 chips.\n"
        "The player positions involved in this game are BB, SB.\n"
        "In this hand, your position is BB, and your holding is [__HOLDING__].\n"
        "Before the flop, SB raise 200 chips.\n\n\n"
        "Now it is your turn to make a move before the flop.\n"
        "To remind you, the current pot size is 300 chips, and your holding is [__HOLDING__].\n"
        "Your current stack: 19900 chips.\n"
        "Legal actions: call, fold, bet/raise.\n"
        "If you bet or raise, the amount must be between 400 and 19900 chips (your stack is 19900 chips).\n\n"
        "Decide on an action based on the strength of your hand on this board, your position, and actions before you. Do not explain your answer.\n"
        "Your optimal action is:"
    ),
    "SB_VS_BB_3BET": (
        "You are a specialist in playing Heads Up No Limit Texas Holdem. The following will be a game scenario and you need to make the optimal decision.\n\n"
        "Here is a game summary:\n\n"
        "The small blind is 50 chips and the big blind is 100 chips. Everyone started with 20000 chips.\n"
        "The player positions involved in this game are SB, BB.\n"
        "In this hand, your position is SB, and your holding is [__HOLDING__].\n"
        "Before the flop, SB raise 225 chips, and BB raise 350 chips.\n\n\n"
        "Now it is your turn to make a move before the flop.\n"
        "To remind you, the current pot size is 575 chips, and your holding is [__HOLDING__].\n"
        "Your current stack: 19775 chips.\n"
        "Legal actions: call, fold, bet/raise.\n"
        "If you bet or raise, the amount must be between 700 and 19775 chips (your stack is 19775 chips).\n\n"
        "Decide on an action based on the strength of your hand on this board, your position, and actions before you. Do not explain your answer.\n"
        "Your optimal action is:"
    ),
    "BB_VS_SB_4BET": (
        "You are a specialist in playing Heads Up No Limit Texas Holdem. The following will be a game scenario and you need to make the optimal decision.\n\n"
        "Here is a game summary:\n\n"
        "The small blind is 50 chips and the big blind is 100 chips. Everyone started with 20000 chips.\n"
        "The player positions involved in this game are BB, SB.\n"
        "In this hand, your position is BB, and your holding is [__HOLDING__].\n"
        "Before the flop, SB raise 200 chips, BB raise 800 chips, and SB raise 1400 chips.\n\n\n"
        "Now it is your turn to make a move before the flop.\n"
        "To remind you, the current pot size is 2200 chips, and your holding is [__HOLDING__].\n"
        "Your current stack: 19200 chips.\n"
        "Legal actions: call, fold, bet/raise.\n"
        "If you bet or raise, the amount must be between 2800 and 19200 chips (your stack is 19200 chips).\n\n"
        "Decide on an action based on the strength of your hand on this board, your position, and actions before you. Do not explain your answer.\n"
        "Your optimal action is:"
    ),
    "BB_VS_SB_LIMP": (
        "You are a specialist in playing Heads Up No Limit Texas Holdem. The following will be a game scenario and you need to make the optimal decision.\n\n"
        "Here is a game summary:\n\n"
        "The small blind is 50 chips and the big blind is 100 chips. Everyone started with 20000 chips.\n"
        "The player positions involved in this game are BB, SB.\n"
        "In this hand, your position is BB, and your holding is [__HOLDING__].\n"
        "Before the flop, SB call.\n\n\n"
        "Now it is your turn to make a move before the flop.\n"
        "To remind you, the current pot size is 200 chips, and your holding is [__HOLDING__].\n"
        "Your current stack: 19900 chips.\n"
        "Legal actions: call, fold, bet/raise.\n"
        "If you bet or raise, the amount must be between 200 and 19900 chips (your stack is 19900 chips).\n\n"
        "Decide on an action based on the strength of your hand on this board, your position, and actions before you. Do not explain your answer.\n"
        "Your optimal action is:"
    ),
}


def cell_label(r: int, c: int) -> str:
    hi, lo = _RANKS[min(r, c)], _RANKS[max(r, c)]
    if r == c:
        return f"{hi}{lo}"
    return f"{hi}{lo}s" if c > r else f"{hi}{lo}o"


def cell_holding_english(r: int, c: int) -> str:
    """One representative combo for the cell, in the prompt's English form."""
    hi, lo = _RANKS[min(r, c)], _RANKS[max(r, c)]
    if r == c:          # pair: two different suits
        c1, c2 = (hi, "h"), (hi, "s")
    elif c > r:         # suited: same suit
        c1, c2 = (hi, "h"), (lo, "h")
    else:               # offsuit: two different suits
        c1, c2 = (hi, "h"), (lo, "s")
    return (f"{_RANK_WORD[c1[0]]} of {_SUIT_WORD[c1[1]]} and "
            f"{_RANK_WORD[c2[0]]} of {_SUIT_WORD[c2[1]]}")


def classify_action(text: str) -> str | None:
    m = _ACTION_RE.search(text or "")
    if not m:
        return None
    first = (m.group(1).strip().lower().split() or [""])[0]
    if first in ("raise", "bet"):
        return "raise"
    if first in ("call", "check", "fold"):
        return first
    return None


def build_work(num_shards: int, shard_id: int) -> list[tuple[str, int, int]]:
    work = [(spot, r, c) for spot in _SPOTS for r in range(13) for c in range(13)]
    return work[shard_id::num_shards]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="jevonmao/llama31-8b-gtow-lora-v4-postflop")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--prompt-batch", type=int, default=8,
                    help="hand-prompts per generate() call (each expands x samples)")
    ap.add_argument("--max-new-tokens", type=int, default=10)
    ap.add_argument("--8bit", dest="eightbit", action="store_true",
                    help="load in 8-bit instead of bf16")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--print-one", action="store_true",
                    help="print the first synthesized prompt (smoke check)")
    args = ap.parse_args()

    work = build_work(args.num_shards, args.shard_id)
    print(f"shard {args.shard_id}/{args.num_shards}: {len(work)} cells  "
          f"x{args.samples} samples  T={args.temperature}  model={args.model}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if args.eightbit:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map={"": 0})
    else:
        try:  # transformers>=5 uses `dtype`; older uses `torch_dtype`
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, device_map={"": 0})
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.eval()

    def sample_batch(prompts: list[str]) -> list[list[str]]:
        msgs = [[{"role": "system", "content": _SYSTEM},
                 {"role": "user", "content": p}] for p in prompts]
        inputs = tok.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, padding=True, truncation=True, max_length=1024,
        ).to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inputs, do_sample=True, temperature=args.temperature,
                num_return_sequences=args.samples,
                max_new_tokens=args.max_new_tokens, pad_token_id=tok.eos_token_id)
        plen = inputs["input_ids"].shape[1]
        texts = [tok.decode(out[i][plen:], skip_special_tokens=True)
                 for i in range(out.shape[0])]
        # out is [len(prompts)*samples] grouped per prompt
        return [texts[i * args.samples:(i + 1) * args.samples]
                for i in range(len(prompts))]

    # results[spot][cell_label] = {raise,call,check,fold,unparsed,n}
    results: dict[str, dict[str, dict]] = {s: {} for s in _SPOTS}

    if args.print_one and work:
        spot, r, c = work[0]
        demo = _TEMPLATES[spot].replace("__HOLDING__", cell_holding_english(r, c))
        print("---- sample prompt ----\n" + demo + "\n-----------------------")

    for start in range(0, len(work), args.prompt_batch):
        chunk = work[start:start + args.prompt_batch]
        prompts = [_TEMPLATES[s].replace("__HOLDING__", cell_holding_english(r, c))
                   for (s, r, c) in chunk]
        groups = sample_batch(prompts)
        for (spot, r, c), samples in zip(chunk, groups):
            cnt: Counter = Counter()
            for t in samples:
                a = classify_action(t)
                cnt["unparsed" if a is None else a] += 1
            results[spot][cell_label(r, c)] = {
                "raise": cnt["raise"], "call": cnt["call"], "check": cnt["check"],
                "fold": cnt["fold"], "unparsed": cnt["unparsed"], "n": len(samples),
            }
        done = start + len(chunk)
        if (start // args.prompt_batch) % 5 == 0:
            print(f"  [{done}/{len(work)}] cells sampled", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "model": args.model, "samples": args.samples,
        "temperature": args.temperature, "shard_id": args.shard_id,
        "num_shards": args.num_shards, "results": results,
    }, indent=0))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
