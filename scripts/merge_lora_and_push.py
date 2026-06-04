#!/usr/bin/env python3
"""Load a LoRA adapter checkpoint, merge into the base model, push to HF Hub.

Standalone helper — used to ship a model from a partial training run before
the full job completes. Mirrors train_sft.py's `_merge_and_push` but doesn't
require the rest of the training pipeline.

Usage:
    python scripts/merge_lora_and_push.py \\
        --base-model meta-llama/Meta-Llama-3.1-8B-Instruct \\
        --adapter-dir /home/jevon/checkpoints/sft-mix-v1/checkpoint-10000 \\
        --merged-dir /home/jevon/checkpoints/sft-mix-v1/merged-step10k \\
        --hub-model-id jevonmao/llama31-8b-poker-mix-v1-step10k
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
log = logging.getLogger("merge_lora_and_push")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--adapter-dir", required=True, type=Path)
    ap.add_argument("--merged-dir", required=True, type=Path)
    ap.add_argument("--hub-model-id", required=True)
    args = ap.parse_args()

    if not args.adapter_dir.exists():
        raise SystemExit(f"adapter dir not found: {args.adapter_dir}")

    log.info("Loading base model %s in bf16 ...", args.base_model)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    log.info("Attaching adapter from %s ...", args.adapter_dir)
    merged = PeftModel.from_pretrained(base, str(args.adapter_dir))

    log.info("Merging adapter into base weights ...")
    merged = merged.merge_and_unload()

    args.merged_dir.mkdir(parents=True, exist_ok=True)
    log.info("Saving merged model to %s ...", args.merged_dir)
    merged.save_pretrained(str(args.merged_dir), safe_serialization=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.save_pretrained(str(args.merged_dir))

    log.info("Pushing %s -> %s ...", args.merged_dir, args.hub_model_id)
    merged.push_to_hub(args.hub_model_id)
    tok.push_to_hub(args.hub_model_id)

    log.info("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
