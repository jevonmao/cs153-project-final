#!/usr/bin/env python3
"""Can the postflop-only v4 8B model issue correct PREFLOP tool calls?

The v4 model (`jevonmao/llama31-8b-gtow-lora-v4-postflop`) was trained
postflop-only by design — the training sbatch says "LLM doesn't need preflop
(range chart handles it)". So preflop, the right behaviour is to *delegate*:
emit a tool call to the GTO range chart (`gto_lookup.preflop`) instead of
guessing an action.

This script tests whether the model — steered only by a tool-aware system
prompt + few-shot demonstrations (no retraining) — emits well-formed, correct
preflop tool calls. For each preflop example in `training_v4/{split}.jsonl`:

  1. Build: system(tool instructions) + few-shot(one per spot) + the spot.
  2. Generate; parse the `<tool_call>{...}</tool_call>`.
  3. Score
       emitted   — a well-formed tool call was produced
       hand_ok   — parsed hand == true hole cards (canonical, order-free)
       spot_ok   — classify_spot(model args) == true spot
       args_ok   — hand_ok AND spot_ok
       action_ok — chart(model args).action == gold action class (end-to-end)
     plus the oracle ceiling chart(true args).action == gold (tool-only error).

`--baseline` instead runs the model's native prompt (emit <action> directly,
no tool) to show how poorly the postflop-only model plays preflop unaided.

Usage:
    conda run -n hunl-sft python scripts/preflop_tool_experiment.py \
        --model jevonmao/llama31-8b-gtow-lora-v4-postflop \
        --split test --max-examples 400
    conda run -n hunl-sft python scripts/preflop_tool_experiment.py \
        --baseline --split test --max-examples 400
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from gto_lookup.preflop import PreflopGto, classify_spot, combo_key, parse_hand  # noqa: E402

_DATA_DIR = _ROOT / "researcher-api-client" / "src" / "data" / "training_v4"
_ACTION_CLASS = {"c": "call", "k": "check", "f": "fold", "b": "raise"}
_FACING_RE = re.compile(r"Before the flop,\s*(.*?)\.\s*(?:\n|$)", re.S)
_TOOLCALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_BARE_JSON_RE = re.compile(r"(\{[^{}]*\"hand\"[^{}]*\})", re.S)
_ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.S | re.I)


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

_SYSTEM_TOOL = (
    "You are an expert Heads-Up No-Limit Hold'em assistant. You have NOT been "
    "trained to act before the flop. For every preflop decision you must NOT "
    "answer with an action. Instead, delegate to the preflop GTO range tool by "
    "emitting exactly one tool call and nothing else:\n"
    "<tool_call>{\"name\": \"preflop_gto\", \"hand\": \"<your two cards as "
    "rank+suit, e.g. Kh5c>\", \"position\": \"<SB or BB>\", \"facing\": \"<the "
    "text after 'Before the flop,' verbatim, or none if you are first to "
    "act>\"}</tool_call>\n"
    "Read your two hole cards from the holding and write them in shorthand "
    "(T,J,Q,K,A for ten/jack/queen/king/ace; c,d,h,s for club/diamond/heart/"
    "spade). Do not add any words outside the tool call."
)

_SYSTEM_BASELINE = (
    "You are an expert poker player. Respond with your action in "
    "<action></action> tags."
)

# (holding-English, position, facing-text, tool-call hand) — one per spot.
_FEWSHOT = [
    ("Ten of Spade and Nine of Heart", "SB", "",
     {"hand": "Ts9h", "position": "SB", "facing": "none"}),
    ("King of Heart and Five of Club", "BB", "SB raise 200 chips",
     {"hand": "Kh5c", "position": "BB", "facing": "SB raise 200 chips"}),
    ("Nine of Diamond and Six of Club", "SB",
     "SB raise 225 chips, and BB raise 350 chips",
     {"hand": "9d6c", "position": "SB",
      "facing": "SB raise 225 chips, and BB raise 350 chips"}),
    ("Nine of Heart and Nine of Diamond", "BB",
     "SB raise 200 chips, BB raise 800 chips, and SB raise 1400 chips",
     {"hand": "9h9d", "position": "BB",
      "facing": "SB raise 200 chips, BB raise 800 chips, and SB raise 1400 chips"}),
    ("King of Spade and Eight of Spade", "BB", "SB call",
     {"hand": "Ks8s", "position": "BB", "facing": "SB call"}),
]


def _mk_user(holding: str, position: str, facing: str) -> str:
    """A compact but faithful preflop user turn."""
    before = f"Before the flop, {facing}.\n" if facing else ""
    return (
        "Heads-Up No-Limit Hold'em. Blinds 50/100, stacks 20000.\n"
        f"Your position is {position}, your holding is [{holding}].\n"
        f"{before}"
        "Now it is your turn to make a move before the flop.\n"
        "Your optimal action is:"
    )


def build_messages(holding: str, position: str, facing: str,
                   n_fewshot: int) -> list[dict]:
    msgs = [{"role": "system", "content": _SYSTEM_TOOL}]
    for hold, pos, fac, call in _FEWSHOT[:n_fewshot]:
        msgs.append({"role": "user", "content": _mk_user(hold, pos, fac)})
        payload = {"name": "preflop_gto", **call}
        msgs.append({"role": "assistant",
                     "content": f"<tool_call>{json.dumps(payload)}</tool_call>"})
    msgs.append({"role": "user", "content": _mk_user(holding, position, facing)})
    return msgs


def parse_tool_call(text: str) -> dict | None:
    m = _TOOLCALL_RE.search(text) or _BARE_JSON_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


# --------------------------------------------------------------------------
# Eval helpers
# --------------------------------------------------------------------------

def extract_facing(human: str) -> str:
    m = _FACING_RE.search(human)
    return m.group(1).strip() if m else ""


def english_holding(human: str) -> str:
    m = re.search(r"holding is \[([^\]]+)\]", human)
    return m.group(1) if m else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="jevonmao/llama31-8b-gtow-lora-v4-postflop")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--data-dir", type=Path, default=_DATA_DIR)
    ap.add_argument("--max-examples", type=int, default=400)
    ap.add_argument("--n-fewshot", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--no-8bit", action="store_true")
    ap.add_argument("--baseline", action="store_true",
                    help="native <action> prompt, no tool (shows unaided preflop)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    gto = PreflopGto()
    rows = [json.loads(l) for l in (args.data_dir / f"{args.split}.jsonl")
            .read_text().splitlines()]
    preflop = [r for r in rows if r.get("street") == "preflop"]
    import random
    random.Random(args.seed).shuffle(preflop)
    if args.max_examples:
        preflop = preflop[:args.max_examples]
    print(f"Evaluating {args.model}")
    print(f"Mode: {'BASELINE (no tool)' if args.baseline else 'TOOL'}  "
          f"split={args.split}  n={len(preflop)}  fewshot={args.n_fewshot}\n")

    print("Loading model...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    if args.no_8bit:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map={"": 0})
    model.eval()
    print("  model loaded.\n")

    def generate(list_msgs: list[list[dict]]) -> list[str]:
        inputs = tok.apply_chat_template(
            list_msgs, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, padding=True, truncation=True, max_length=2048,
        ).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        plen = inputs["input_ids"].shape[1]
        return [tok.decode(out[i][plen:], skip_special_tokens=True)
                for i in range(len(list_msgs))]

    # tallies
    n = 0
    emitted = 0
    hand_ok = 0
    spot_ok = 0
    args_ok = 0
    action_ok = 0       # end-to-end: chart(model args) == gold
    oracle_ok = 0       # ceiling: chart(true args) == gold
    baseline_ok = 0     # native action == gold (baseline mode)
    by_spot_total: Counter = Counter()
    by_spot_emit: Counter = Counter()
    by_spot_args: Counter = Counter()
    writer = open(args.out, "w") if args.out else None

    for start in range(0, len(preflop), args.batch_size):
        batch = preflop[start:start + args.batch_size]
        prompts = []
        metas = []
        for r in batch:
            human = r["conversations"][1]["value"]
            holding = english_holding(human)
            facing = extract_facing(human)
            pos = r["position"]
            true_spot = classify_spot(pos, facing)
            gold = _ACTION_CLASS.get(r["action"][0], "?")
            metas.append((r, holding, facing, pos, true_spot, gold))
            if args.baseline:
                prompts.append([{"role": "system", "content": _SYSTEM_BASELINE},
                                {"role": "user", "content": human}])
            else:
                prompts.append(build_messages(holding, pos, facing, args.n_fewshot))
        outs = generate(prompts)

        for (r, holding, facing, pos, true_spot, gold), out in zip(metas, outs):
            n += 1
            if true_spot:
                by_spot_total[true_spot] += 1

            if args.baseline:
                m = _ACTION_RE.search(out)
                pred = (m.group(1).strip().lower().split() or [""])[0] if m else ""
                pred = {"bet": "raise", "b": "raise"}.get(pred, pred)
                ok = (pred == gold) or (pred.startswith("b") and gold == "raise")
                baseline_ok += int(ok)
                if writer:
                    writer.write(json.dumps({"hole": r["hole_cards"], "spot": true_spot,
                                             "gold": gold, "pred": pred, "raw": out}) + "\n")
                continue

            call = parse_tool_call(out)
            rec = {"hole": r["hole_cards"], "spot": true_spot, "gold": gold,
                   "raw": out[:200]}
            if call is None:
                if writer:
                    writer.write(json.dumps({**rec, "emitted": False}) + "\n")
                continue
            emitted += 1
            if true_spot:
                by_spot_emit[true_spot] += 1

            # hand correctness
            m_hand = call.get("hand", "")
            try:
                model_combo = parse_hand(str(m_hand))
            except ValueError:
                model_combo = None
            true_combo = combo_key([r["hole_cards"][:2], r["hole_cards"][2:]])
            h_ok = model_combo == true_combo
            hand_ok += int(h_ok)

            # spot correctness (from model's own position+facing args)
            model_spot = classify_spot(str(call.get("position", pos)),
                                       str(call.get("facing", "")))
            s_ok = model_spot == true_spot
            spot_ok += int(s_ok)
            if h_ok and s_ok:
                args_ok += 1
                if true_spot:
                    by_spot_args[true_spot] += 1

            # end-to-end action from MODEL's args
            if model_combo and model_spot:
                res = gto.lookup_spot(model_combo, model_spot)
                a = res.action
                action_ok += int(a == gold or (a == "check" and gold == "check"))

            # oracle ceiling from TRUE args
            if true_spot:
                ores = gto.lookup_spot(r["hole_cards"], true_spot)
                oracle_ok += int(ores.action == gold)

            if writer:
                writer.write(json.dumps({**rec, "emitted": True,
                                         "model_hand": m_hand, "model_combo": model_combo,
                                         "true_combo": true_combo, "model_spot": model_spot,
                                         "hand_ok": h_ok, "spot_ok": s_ok}) + "\n")

    if writer:
        writer.close()

    print("=" * 64)
    if args.baseline:
        print(f"BASELINE (postflop-only model, native <action>, no tool)")
        print(f"  preflop action accuracy: {baseline_ok}/{n} = "
              f"{100*baseline_ok/max(n,1):.1f}%")
        return

    print(f"TOOL-CALL EXPERIMENT  (model={args.model})")
    print(f"  examples                 : {n}")
    print(f"  emitted well-formed call : {emitted}/{n} = {100*emitted/max(n,1):.1f}%")
    print(f"  hand correct             : {hand_ok}/{n} = {100*hand_ok/max(n,1):.1f}%")
    print(f"  spot correct             : {spot_ok}/{n} = {100*spot_ok/max(n,1):.1f}%")
    print(f"  args fully correct       : {args_ok}/{n} = {100*args_ok/max(n,1):.1f}%")
    print(f"    (of emitted)           : {args_ok}/{emitted} = "
          f"{100*args_ok/max(emitted,1):.1f}%")
    print()
    print(f"  end-to-end action match  : {action_ok}/{n} = {100*action_ok/max(n,1):.1f}%")
    print(f"  oracle ceiling (true args): {oracle_ok}/{n} = "
          f"{100*oracle_ok/max(n,1):.1f}%")
    print()
    print(f"  {'spot':18s} {'n':>5s} {'emit%':>7s} {'args%':>7s}")
    for spot in gto.covered_spots():
        t = by_spot_total[spot]
        if not t:
            continue
        print(f"  {spot:18s} {t:>5d} {100*by_spot_emit[spot]/t:>6.1f}% "
              f"{100*by_spot_args[spot]/t:>6.1f}%")


if __name__ == "__main__":
    main()
