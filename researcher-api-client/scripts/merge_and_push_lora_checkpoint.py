#!/usr/bin/env python3
"""Merge a saved LoRA/DoRA adapter checkpoint into the base model and push
the merged model to the HF Hub.

Use this to publish a partial-training checkpoint (e.g., when train_sft.py
hit walltime before `trainer.train()` returned, so its end-of-train merge
never ran). Adapter dirs produced by HF Trainer's save_steps live at
``<output-dir>/checkpoint-<step>/`` and contain ``adapter_model.safetensors``
plus ``adapter_config.json`` — point ``--adapter-dir`` at one of those.

Usage:
    python scripts/merge_and_push_lora_checkpoint.py \\
        --adapter-dir .../outputs/llama3.1-8b-gtow-lora-v4-postflop/checkpoint-1050 \\
        --hub-model-id jevonmao/llama31-8b-gtow-lora-v4-postflop-step1050
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

log = logging.getLogger("merge_and_push")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--adapter-dir", type=Path, required=True,
                   help="Directory containing adapter_model.safetensors + adapter_config.json.")
    p.add_argument("--hub-model-id", required=True,
                   help="Destination HF repo (e.g., jevonmao/llama31-8b-gtow-lora-v4-postflop).")
    p.add_argument("--merged-dir", type=Path, default=None,
                   help="Local scratch dir for the merged model. Default: <adapter-dir>-merged.")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    if not args.adapter_dir.exists():
        raise SystemExit(f"adapter-dir not found: {args.adapter_dir}")
    if not (args.adapter_dir / "adapter_config.json").exists():
        raise SystemExit(f"no adapter_config.json under {args.adapter_dir}")

    merged_dir = args.merged_dir or args.adapter_dir.parent / f"{args.adapter_dir.name}-merged"

    log.info("Loading base model %s (bf16) ...", args.base_model)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    log.info("Attaching adapter from %s ...", args.adapter_dir)
    merged = PeftModel.from_pretrained(base, str(args.adapter_dir))
    log.info("Merging adapter into base weights ...")
    merged = merged.merge_and_unload()

    log.info("Saving merged model to %s ...", merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.save_pretrained(str(merged_dir))

    log.info("Pushing %s to %s ...", merged_dir, args.hub_model_id)
    merged.push_to_hub(args.hub_model_id)
    tok.push_to_hub(args.hub_model_id)

    log.info("Done. https://huggingface.co/%s", args.hub_model_id)


if __name__ == "__main__":
    main()
