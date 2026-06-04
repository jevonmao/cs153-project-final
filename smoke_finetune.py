"""Minimal QLoRA SFT smoke run on the v2 (pre-action-fixed) dataset.

Mirrors `scripts/autotrain-config.yml`: Llama-3.1-8B-Instruct, int4 base,
LoRA r=16 α=32 on all-linear, paged_adamw_8bit, cosine schedule. Trains for
a small number of steps (default 300, ~30 min on 4090) to validate that the
fix produces a directionally healthier model before committing to the full
AutoTrain run.

After training, merges the adapter into the base and saves to OUT_DIR/merged
for vLLM to serve.

Usage:
    /home/jevon/miniforge3/envs/hunl-sft/bin/python smoke_finetune.py \\
        --train-file researcher-api-client/src/data/training_v2/train.jsonl \\
        --val-file researcher-api-client/src/data/training_v2/val.jsonl \\
        --out-dir /home/jevon/sft-smoke-v2 \\
        --max-steps 300
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

log = logging.getLogger("smoke_finetune")

_ROLE_MAP = {"system": "system", "human": "user", "gpt": "assistant"}

# Assistant-only loss requires {% generation %} markers in the chat template.
_LLAMA31_ORIGINAL_MSG_BLOCK = (
    "    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}\n"
    "        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' }}"
)
_LLAMA31_TRAINING_MSG_BLOCK = (
    "    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}\n"
    "        {%- if message.role == 'assistant' %}\n"
    "            {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
    "{% generation %}{{- message['content'] | trim + '<|eot_id|>' }}{% endgeneration %}\n"
    "        {%- else %}\n"
    "            {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'+ message['content'] | trim + '<|eot_id|>' }}\n"
    "        {%- endif %}"
)


def _sharegpt_to_messages(row: dict) -> dict:
    return {"messages": [
        {"role": _ROLE_MAP[t["from"]], "content": t["value"]}
        for t in row["conversations"]
    ]}


def _load(path: Path):
    ds = load_dataset("json", data_files=str(path), split="train")
    return ds.map(_sharegpt_to_messages, remove_columns=ds.column_names)


def _patch_template(template: str) -> str:
    if _LLAMA31_ORIGINAL_MSG_BLOCK not in template:
        raise RuntimeError("Llama-3.1 chat template format changed; re-derive _LLAMA31_ORIGINAL_MSG_BLOCK.")
    return template.replace(_LLAMA31_ORIGINAL_MSG_BLOCK, _LLAMA31_TRAINING_MSG_BLOCK, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-file", required=True, type=Path)
    ap.add_argument("--val-file", required=True, type=Path)
    ap.add_argument("--base-model", default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--eval-steps", type=int, default=150)
    ap.add_argument("--save-steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-merge", action="store_true",
                    help="Don't merge LoRA into base after training (saves disk + time).")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Data -----------------------------------------------------------------
    log.info("Loading data ...")
    train_ds = _load(args.train_file)
    val_ds = _load(args.val_file)
    log.info("train=%d val=%d", len(train_ds), len(val_ds))

    # ---- Tokenizer ------------------------------------------------------------
    log.info("Loading tokenizer ...")
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    tok.chat_template = _patch_template(tok.chat_template)

    # ---- 4-bit base model -----------------------------------------------------
    log.info("Loading 4-bit base %s ...", args.base_model)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    # ---- SFT config -----------------------------------------------------------
    cfg = SFTConfig(
        output_dir=str(args.out_dir),
        num_train_epochs=1.0,  # ignored when max_steps > 0
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        bf16=True,
        optim="paged_adamw_8bit",
        max_length=args.max_seq_len,
        packing=False,
        assistant_only_loss=True,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        load_best_model_at_end=False,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        report_to=[],
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        peft_config=lora,
    )

    log.info("Starting QLoRA training for %d steps ...", args.max_steps)
    trainer.train()

    log.info("Saving adapter to %s", args.out_dir)
    trainer.save_model(str(args.out_dir))
    tok.save_pretrained(str(args.out_dir))
    with open(args.out_dir / "smoke_args.json", "w") as f:
        json.dump({k: str(v) for k, v in vars(args).items()}, f, indent=2)

    if args.skip_merge:
        log.info("Done (--skip-merge). Adapter saved at %s", args.out_dir)
        return

    # ---- Merge ---------------------------------------------------------------
    merged_dir = args.out_dir / "merged"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    del trainer, model
    torch.cuda.empty_cache()

    log.info("Reloading base in bf16 (full precision) for merge ...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    log.info("Attaching adapter for merge ...")
    merged = PeftModel.from_pretrained(base, str(args.out_dir))
    merged = merged.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    log.info("Saving merged model to %s", merged_dir)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)

    # Drop the patched chat template when saving — vLLM needs the inference template.
    inference_tok = AutoTokenizer.from_pretrained(args.base_model)
    if inference_tok.pad_token is None:
        inference_tok.pad_token = inference_tok.eos_token
    inference_tok.save_pretrained(str(merged_dir))

    log.info("Done. Merged model at %s — point vLLM at this path.", merged_dir)


if __name__ == "__main__":
    main()
