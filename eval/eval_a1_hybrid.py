#!/usr/bin/env python3
"""A1 full-test-set eval for the postflop-only v4 model + preflop GTO tool.

The v4 model (`jevonmao/llama31-8b-gtow-lora-v4-postflop`) was trained
postflop-only by design; preflop it delegates to the `gto_lookup` range chart
via a tool call. This harness runs the **full A1 test set** (the same
`training_v3/test.jsonl`, 3,201 decisions, that the earlier A1 table used) so
the hybrid agent gets one preflop-inclusive number, scored in the A1 format and
directly comparable to the historical A1 rows.

Routing (per the "model emits tool call" choice):

  * **preflop** decisions  → the model is given the tool-aware system prompt +
    few-shot demos (verbatim from `scripts/preflop_tool_experiment.py`); it
    must emit a `<tool_call>`; we parse the model's own args, run the chart, and
    take the chart's recommended action as the prediction. A missing/invalid
    call counts as unparsed (no oracle fallback).
  * **postflop** decisions → the model is run on its native prompt and emits
    `<action>` directly — identical to `gto_dataset_eval_local_models.py`.

Predictions from both paths are merged in original order and scored with the
shared `_compute_metrics`, plus per-street / per-position breakdowns and preflop
tool diagnostics (emission rate, args-correct, coverage, oracle ceiling).

Usage
-----
  conda run -n hunl-sft python eval/eval_a1_hybrid.py \
      --model jevonmao/llama31-8b-gtow-lora-v4-postflop \
      --test-file researcher-api-client/src/data/training_v3/test.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "eval"))
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

from gto_dataset_eval_local_models import (  # noqa: E402
    ParsedAction,
    _compute_metrics,
    _direction,
    _extract_action_text,
    _load_test_set,
    _parse_action,
    _run_inference,
    _unload_model,
    _DEFAULT_OUT_DIR,
    _DEFAULT_TEST_FILE,
)
from gto_lookup.preflop import PreflopGto, classify_spot, parse_hand  # noqa: E402
# Reuse the validated, tuned preflop tool-call prompt + parsing verbatim.
from preflop_tool_experiment import (  # noqa: E402
    build_messages,
    english_holding,
    extract_facing,
    parse_tool_call,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("eval_a1_hybrid")


def _load_model_single_gpu(model_id: str):
    """Load the full model onto one GPU (no device_map='auto' CPU offload).

    'auto' silently offloads layers to CPU when VRAM is tight, leaving params on
    the meta device and crashing generate(). Pinning device 0 fails loudly on a
    too-small GPU instead — pair with a 24 GB GPU in the sbatch.
    """
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log.info("Loading tokenizer + model on cuda:0: %s", model_id)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    # Turing GPUs (titanrtx / 2080ti, sm_75) have no native bf16 — running bf16
    # there falls back to slow emulation. Use fp16 (tensor-core path) on any
    # pre-Ampere GPU; bf16 on Ampere+ (sm_80+). Negligible effect on greedy
    # action-accuracy, ~5x faster on Turing.
    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    log.info("GPU sm_%d%d → dtype %s", *torch.cuda.get_device_capability(0), dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, device_map={"": 0})
    model.eval()
    log.info("Model loaded in %.1f s", time.perf_counter() - t0)
    return tok, model


def _preflop_prediction(out: str, gto: PreflopGto) -> tuple[ParsedAction, dict]:
    """Model output on a preflop spot → (prediction, diagnostics).

    The prediction is the chart's recommended action computed from the MODEL's
    own tool-call args (faithful to "the model emits the tool call"). Diagnostics
    track emission / arg correctness for the report.
    """
    diag = {"emitted": False, "hand_ok": None, "spot_ok": None, "covered": None}
    call = parse_tool_call(out)
    if call is None:
        return ParsedAction("unknown", None, out[:80]), diag
    diag["emitted"] = True
    try:
        model_combo = parse_hand(str(call.get("hand", "")))
    except ValueError:
        model_combo = None
    model_spot = classify_spot(str(call.get("position", "")), str(call.get("facing", "")))
    if not model_combo or not model_spot:
        return ParsedAction("unknown", None, out[:80]), diag
    res = gto.lookup_spot(model_combo, model_spot)
    diag["covered"] = bool(res.covered)
    if not res.covered or res.action is None:
        return ParsedAction("unknown", None, out[:80]), diag
    return ParsedAction(res.action, res.amount_chips, f"tool:{res.action}"), diag


def _breakdown(examples, preds, golds) -> dict:
    """Per-street and per-position type-accuracy."""
    street = defaultdict(lambda: [0, 0])
    pos = defaultdict(lambda: [0, 0])
    for ex, p, g in zip(examples, preds, golds):
        ok = int(p.action_type == g.action_type)
        street[ex["street"]][0] += ok
        street[ex["street"]][1] += 1
        pos[ex["position"]][0] += ok
        pos[ex["position"]][1] += 1
    fmt = lambda d: {k: {"acc": round(v[0] / v[1], 4), "n": v[1]} for k, v in d.items()}
    return {"by_street": fmt(street), "by_position": fmt(pos)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="jevonmao/llama31-8b-gtow-lora-v4-postflop")
    ap.add_argument("--test-file", type=Path, default=_DEFAULT_TEST_FILE)
    ap.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR)
    ap.add_argument("--tag", default="a1_hybrid_v4_lora",
                    help="Output basename for the per-example JSONL + summary key")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-fewshot", type=int, default=5)
    ap.add_argument("--max-new-tokens-postflop", type=int, default=40)
    ap.add_argument("--max-new-tokens-preflop", type=int, default=96)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if not args.test_file.exists():
        sys.exit(f"test file not found: {args.test_file}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    examples = _load_test_set(args.test_file, args.limit)
    pre_idx = [i for i, e in enumerate(examples) if e["street"] == "preflop"]
    post_idx = [i for i, e in enumerate(examples) if e["street"] != "preflop"]
    log.info("Loaded %d examples (%d preflop → tool, %d postflop → model)",
             len(examples), len(pre_idx), len(post_idx))

    gto = PreflopGto()
    tokenizer, model = _load_model_single_gpu(args.model)

    preds: list[ParsedAction] = [ParsedAction("unknown", None, "")] * len(examples)
    parse_ok: list[bool] = [False] * len(examples)
    diags: dict[int, dict] = {}

    # ---- postflop: native <action> path (identical to A1 harness) ----
    if post_idx:
        log.info("Postflop inference (%d, native <action>)…", len(post_idx))
        post_ex = [examples[i] for i in post_idx]
        outs = _run_inference(tokenizer, model, post_ex, args.batch_size,
                              args.max_new_tokens_postflop)
        for i, gen in zip(post_idx, outs):
            txt = _extract_action_text(gen)
            preds[i] = _parse_action(txt)
            parse_ok[i] = txt is not None
            examples[i]["_generated"] = gen

    # ---- preflop: model-emitted tool call → chart action ----
    if pre_idx:
        log.info("Preflop inference (%d, tool call → chart)…", len(pre_idx))
        tool_ex = []
        for i in pre_idx:
            human = examples[i]["messages"][1]["content"]
            tool_ex.append({"messages": build_messages(
                english_holding(human), examples[i]["position"],
                extract_facing(human), args.n_fewshot)})
        outs = _run_inference(tokenizer, model, tool_ex, args.batch_size,
                              args.max_new_tokens_preflop)
        for i, gen in zip(pre_idx, outs):
            pred, diag = _preflop_prediction(gen, gto)
            preds[i] = pred
            parse_ok[i] = pred.action_type != "unknown"
            diags[i] = diag
            examples[i]["_generated"] = gen

    _unload_model(model)

    golds = [e["gold_parsed"] for e in examples]
    metrics = _compute_metrics(preds, golds, parse_ok)
    metrics["model_id"] = args.model
    metrics.update(_breakdown(examples, preds, golds))

    # Preflop tool diagnostics: how often the model emitted a usable call and
    # how often the spot it described is chart-covered. (The chart-vs-gold
    # oracle ceiling is measured separately by preflop_tool_validate.py.)
    if pre_idx:
        emit = sum(diags[i]["emitted"] for i in pre_idx)
        covered = sum(bool(diags[i]["covered"]) for i in pre_idx)
        metrics["preflop_tool"] = {
            "n": len(pre_idx),
            "emit_rate": round(emit / len(pre_idx), 4),
            "covered_rate": round(covered / len(pre_idx), 4),
        }

    # Write per-example records + summary.
    rec_path = args.out_dir / f"{args.tag}.jsonl"
    with open(rec_path, "w") as f:
        for ex, p, g, ok in zip(examples, preds, golds, parse_ok):
            f.write(json.dumps({
                "street": ex["street"], "position": ex["position"],
                "gold_raw": ex["gold_raw"], "gold_type": g.action_type,
                "gold_amount": g.amount, "pred_type": p.action_type,
                "pred_amount": p.amount, "parse_ok": ok,
                "type_correct": p.action_type == g.action_type,
                "dir_correct": _direction(p.action_type) == _direction(g.action_type),
                "generated": ex.get("_generated", "")[:300],
            }) + "\n")

    summary_path = args.out_dir / "a1_hybrid_summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    summary[args.tag] = metrics
    summary_path.write_text(json.dumps(summary, indent=2))

    # ---- report ----
    print("\n" + "=" * 60)
    print(f"A1 HYBRID EVAL — {args.model}")
    print(f"  test set: {args.test_file.name}  (n={metrics['n']})")
    print(f"  Type Acc : {metrics['action_type_acc']*100:.1f}%   "
          f"Dir Acc: {metrics['direction_acc']*100:.1f}%   "
          f"Parse: {metrics['parse_rate']*100:.1f}%")
    print("  By street:")
    for s in ("preflop", "flop", "turn", "river"):
        if s in metrics["by_street"]:
            d = metrics["by_street"][s]
            print(f"    {s:8s} {d['acc']*100:5.1f}%  (n={d['n']})")
    print("  By position:")
    for p in ("BB", "SB"):
        if p in metrics["by_position"]:
            d = metrics["by_position"][p]
            print(f"    {p:8s} {d['acc']*100:5.1f}%  (n={d['n']})")
    if "preflop_tool" in metrics:
        t = metrics["preflop_tool"]
        print(f"  Preflop tool: emit {t['emit_rate']*100:.1f}%  "
              f"covered {t['covered_rate']*100:.1f}%  (n={t['n']})")
    print(f"  gold dist: {metrics['gold_type_counts']}")
    print(f"  pred dist: {metrics['pred_type_counts']}")
    print(f"\n  per-example → {rec_path}\n  summary → {summary_path}")


if __name__ == "__main__":
    main()
