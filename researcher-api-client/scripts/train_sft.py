#!/usr/bin/env python3
"""LoRA SFT of Llama-3.1-8B-Instruct on the GTO Wizard ShareGPT dataset.

Reads ``researcher-api-client/src/data/training_vN/{train,val}.jsonl`` (produced
by ``prepare_training_data.py``), fine-tunes a LoRA adapter on top of
``meta-llama/Meta-Llama-3.1-8B-Instruct``, optionally merges the adapter into
the base model, and optionally pushes the merged checkpoint to the HF Hub so
``pokerbench.py --model <repo>`` can load it directly.

Defaults to 4-bit NF4 QLoRA (~10-12 GB peak, fits a 24 GB GPU); pass
``--bf16-base`` for a full-bf16 base instead (~20-22 GB peak).

Usage (smoke test, ~5 min):
    conda activate hunl-sft
    cd researcher-api-client
    python scripts/train_sft.py --max-steps 20 --eval-steps 10 --save-steps 10 \
        --output-dir /tmp/sft-smoke

Full run (~6-10 h on RTX 4090):
    huggingface-cli login   # or `export HF_TOKEN=...`
    python scripts/train_sft.py --push-to-hub --hub-model-id <user>/llama3.1-8b-gtow-lora \
        --wandb-project gtow-lora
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
from peft import LoraConfig, PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
)
from trl import SFTConfig, SFTTrainer

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _SCRIPT_DIR.parent  # researcher-api-client/

_DEFAULT_TRAIN = _PROJECT_DIR / "src" / "data" / "training_v3" / "train.jsonl"
_DEFAULT_VAL = _PROJECT_DIR / "src" / "data" / "training_v3" / "val.jsonl"
_DEFAULT_BASE = "meta-llama/Meta-Llama-3.1-8B-Instruct"
_DEFAULT_OUTDIR = _PROJECT_DIR / "outputs" / "llama3.1-8b-gtow-lora"

# ShareGPT → HF messages role mapping.
_ROLE_MAP = {"system": "system", "human": "user", "gpt": "assistant"}

# Constant system prompt — must match what inference uses at decision time
# (llm_vs_llm.GTOW_SYSTEM_PROMPT). Mirrored here to reconstruct chat-format
# messages when loading the HF Hub tabular dataset (which stores prompt and
# response as separate columns, without the system turn).
_SYSTEM_PROMPT = (
    "You are an expert poker player. Respond with your action in "
    "<action></action> tags."
)

log = logging.getLogger("train_sft")


# ---------------------------------------------------------------------------
# Dataset prep
# ---------------------------------------------------------------------------


def _sharegpt_to_messages(row: dict) -> dict:
    """ShareGPT row → HF chat-template messages row."""
    return {
        "messages": [
            {"role": _ROLE_MAP[turn["from"]], "content": turn["value"]}
            for turn in row["conversations"]
        ]
    }


def _tabular_to_messages(row: dict) -> dict:
    """Hub tabular row (prompt, response, ...) → chat-format messages."""
    return {
        "messages": [
            {"role": "system",    "content": _SYSTEM_PROMPT},
            {"role": "user",      "content": row["prompt"]},
            {"role": "assistant", "content": row["response"]},
        ]
    }


def _load_split_local(path: Path, postflop_only: bool = False):
    """Load ShareGPT JSONL with a `conversations` field (legacy local path)."""
    ds = load_dataset("json", data_files=str(path), split="train")
    if postflop_only and "street" in ds.column_names:
        before = len(ds)
        ds = ds.filter(lambda r: r["street"] != "preflop")
        log.info("  postflop-only filter: %d -> %d", before, len(ds))
    return ds.map(_sharegpt_to_messages, remove_columns=ds.column_names)


def _load_split_hub(repo_id: str, split: str, postflop_only: bool = False):
    """Load the tabular HF Hub dataset (prompt/response/street/...) and
    reconstruct chat-format messages."""
    ds = load_dataset(repo_id, split=split)
    if postflop_only and "street" in ds.column_names:
        before = len(ds)
        ds = ds.filter(lambda r: r["street"] != "preflop")
        log.info("  %s postflop-only filter: %d -> %d", split, before, len(ds))
    return ds.map(_tabular_to_messages, remove_columns=ds.column_names)


# ---------------------------------------------------------------------------
# Chat-template patch for assistant-only loss
# ---------------------------------------------------------------------------

# TRL's `assistant_only_loss=True` requires the chat template to mark the
# assistant content with `{% generation %}...{% endgeneration %}` so the
# collator can mask everything else from the loss.  Llama-3.1's default
# template lacks these markers, so we patch the single message-rendering
# branch in-place.  The patched template tokenises identically to the original
# (the markers are jinja metadata, not output tokens), so train/inference
# parity is preserved — and we never save this patched template into the
# pushed merged model.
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


def _patch_chat_template_for_training(template: str) -> str:
    if _LLAMA31_ORIGINAL_MSG_BLOCK not in template:
        raise RuntimeError(
            "Could not locate the Llama-3.1 assistant-message block in the chat "
            "template — the template format may have changed.  Patch needs review."
        )
    return template.replace(_LLAMA31_ORIGINAL_MSG_BLOCK, _LLAMA31_TRAINING_MSG_BLOCK, 1)


# ---------------------------------------------------------------------------
# Merge + push
# ---------------------------------------------------------------------------


def _merge_and_push(
    base_model_name: str,
    adapter_dir: Path,
    hub_model_id: str,
    merged_dir: Path,
) -> None:
    """Reload the saved LoRA adapter, merge into the base model, push to Hub."""
    log.info("Reloading base model in bf16 for merge...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    log.info("Attaching adapter from %s ...", adapter_dir)
    merged = PeftModel.from_pretrained(base, str(adapter_dir))
    log.info("Merging adapter into base weights ...")
    merged = merged.merge_and_unload()

    log.info("Saving merged model to %s ...", merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)

    tok = AutoTokenizer.from_pretrained(base_model_name)
    tok.save_pretrained(str(merged_dir))

    log.info("Pushing %s to %s ...", merged_dir, hub_model_id)
    # transformers 5.x dropped `safe_serialization` from push_to_hub; the
    # save_pretrained above already wrote safetensors, so this just uploads.
    merged.push_to_hub(hub_model_id)
    tok.push_to_hub(hub_model_id)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-file", type=Path, default=_DEFAULT_TRAIN)
    p.add_argument("--val-file", type=Path, default=_DEFAULT_VAL)
    p.add_argument("--base-model", default=_DEFAULT_BASE)
    p.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTDIR)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max-steps", type=int, default=-1, help="If >0, override epochs (useful for smoke tests).")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=1, help="Per-device train batch size.")
    p.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps.")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--logging-steps", type=int, default=20)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--push-to-hub", action="store_true")
    p.add_argument("--hub-model-id", default=None,
                   help="HF repo to push the merged model to (required with --push-to-hub).")
    p.add_argument("--wandb-project", default=None,
                   help="If set (and `wandb` is installed + logged in), report metrics to this project.")
    p.add_argument("--wandb-run-name", default=None,
                   help="WandB run name (defaults to the output-dir basename).")
    p.add_argument("--bf16-base", action="store_true",
                   help="Load the base model in bf16 instead of 4-bit NF4. "
                        "Default is 4-bit QLoRA (~10-12 GB peak vs ~20-22 GB).")
    p.add_argument("--hub-dataset", default=None,
                   help="HF dataset repo id (tabular schema: prompt/response/"
                        "street/...). If set, overrides --train-file/--val-file "
                        "and loads the `train` and `validation` splits from "
                        "the Hub. Example: jevonmao/gtow-llama-sft-v3.")
    p.add_argument("--postflop-only", action="store_true",
                   help="Drop preflop examples from train+val (deployment uses "
                        "a range chart for preflop, so preflop training is "
                        "wasted capacity).")
    p.add_argument("--early-stopping-patience", type=int, default=0,
                   help="If >0, stop when N consecutive evals don't improve "
                        "eval_loss. v3 trainer_state shows the optimum at "
                        "step 3000/4797; with eval_steps=50 and patience=5 the "
                        "trainer halts ~250 steps past the optimum, saving "
                        "the wasted epoch-2-and-3 compute v3 burned.")
    p.add_argument("--use-dora", action="store_true",
                   help="Use DoRA (Weight-Decomposed LoRA) instead of plain "
                        "LoRA. Composes with 4-bit quantization (QDoRA). "
                        "~1.5-2x slower per step; same inference cost after "
                        "merge.")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    if args.push_to_hub and not args.hub_model_id:
        sys.exit("--push-to-hub requires --hub-model-id")
    if not args.hub_dataset:
        if not args.train_file.exists():
            sys.exit(f"train file not found: {args.train_file}")
        if not args.val_file.exists():
            sys.exit(f"val file not found: {args.val_file}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Datasets ----------------------------------------------------------
    log.info("Loading train/val datasets ...")
    if args.hub_dataset:
        log.info("  source: HF Hub repo %s (tabular)", args.hub_dataset)
        train_ds = _load_split_hub(args.hub_dataset, "train", args.postflop_only)
        val_ds = _load_split_hub(args.hub_dataset, "validation", args.postflop_only)
    else:
        log.info("  source: local ShareGPT JSONL")
        train_ds = _load_split_local(args.train_file, args.postflop_only)
        val_ds = _load_split_local(args.val_file, args.postflop_only)
    log.info("  train=%d  val=%d", len(train_ds), len(val_ds))

    # ---- Tokenizer + model -------------------------------------------------
    log.info("Loading tokenizer %s ...", args.base_model)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    # The chat-template patch with `{% generation %}` markers is only useful
    # alongside TRL 0.14+'s `assistant_only_loss=True`. We're pinned <0.13, so
    # leave the stock Llama-3.1 template in place.

    # TRL 0.12's SFTTrainer doesn't auto-apply the chat template to a
    # `messages` column — it expects a pre-formatted `text` field. Map both
    # splits now so the trainer can find them.
    def _apply_chat_template(row: dict) -> dict:
        return {
            "text": tok.apply_chat_template(
                row["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        }

    train_ds = train_ds.map(_apply_chat_template, remove_columns=["messages"])
    val_ds = val_ds.map(_apply_chat_template, remove_columns=["messages"])
    log.info("Applied chat template; train=%d val=%d", len(train_ds), len(val_ds))

    # 4-bit NF4 QLoRA by default — frozen base in 4-bit (~5 GB) keeps the run
    # well inside a 24 GB GPU.  TRL's SFTTrainer detects the quantized model
    # and applies `prepare_model_for_kbit_training` when `peft_config` is set.
    quant_config = None
    if not args.bf16_base:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    # Under DDP (torchrun / accelerate launch --multi_gpu) each rank must
    # load its own copy onto its own GPU. `device_map="auto"` would shard
    # across visible GPUs per rank — wrong for DDP. Use the per-process
    # device when LOCAL_RANK is set, else fall back to "auto" for the
    # single-GPU path.
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank >= 0:
        device_map = {"": local_rank}
        log.info("DDP detected (LOCAL_RANK=%d) — pinning model to that GPU", local_rank)
    else:
        device_map = "auto"

    log.info("Loading base model %s (%s) ...", args.base_model,
             "bf16" if args.bf16_base else "4-bit NF4 QLoRA")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        quantization_config=quant_config,
        device_map=device_map,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False  # required with gradient_checkpointing

    # ---- LoRA config -------------------------------------------------------
    # use_dora=True turns plain LoRA into DoRA (Weight-Decomposed LoRA): each
    # weight is split into magnitude + direction; LoRA updates the direction
    # and a separate trainable vector updates the magnitude. Composes with
    # 4-bit quantization (QDoRA) on PEFT >= 0.13. Per-step cost is ~1.5-2x
    # vs plain LoRA, and inference is unchanged after merge.
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_dora=args.use_dora,
    )
    if args.use_dora:
        log.info("LoRA variant: DoRA enabled (use_dora=True)")

    # ---- WandB (optional) --------------------------------------------------
    report_to: list[str] = []
    run_name = args.wandb_run_name or args.output_dir.name
    if args.wandb_project:
        try:
            import wandb  # noqa: F401
        except ImportError:
            log.warning("--wandb-project set but `wandb` not installed; skipping.")
        else:
            os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
            # The merged model is pushed to the HF Hub, not WandB — don't
            # upload multi-GB checkpoints as run artifacts.
            os.environ.setdefault("WANDB_LOG_MODEL", "false")
            report_to.append("wandb")
            log.info("Logging to WandB project %s (run %s)",
                     args.wandb_project, run_name)

    # ---- SFT config --------------------------------------------------------
    cfg = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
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
        max_seq_length=args.max_seq_len,
        packing=False,
        dataset_text_field="text",
        # assistant_only_loss was added in TRL 0.14; we're pinned <0.13 for
        # NGC torch 2.6.0a0 compat, so loss runs over the whole conversation.
        # Minor efficiency hit (model spends some capacity learning to predict
        # the user turn) — acceptable for a single epoch on 600k records.
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        report_to=report_to,
        run_name=run_name,
        seed=args.seed,
        # `dataset_kwargs` was added in TRL 0.12; we're pinned <0.12 for
        # transformers 4.45 compat (NGC torch 2.6.0a0).
    )

    # ---- Trainer -----------------------------------------------------------
    callbacks = []
    if args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience=args.early_stopping_patience,
        ))
        log.info("EarlyStoppingCallback enabled (patience=%d evals)",
                 args.early_stopping_patience)

    # TRL 0.11 uses the legacy `tokenizer=` kwarg; `processing_class=` was
    # added in 0.12. We're pinned <0.12.
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tok,
        peft_config=lora,
        callbacks=callbacks,
    )

    # Auto-resume from the latest checkpoint in output_dir, if any.
    resume = any(
        p.name.startswith("checkpoint-") and p.is_dir()
        for p in args.output_dir.iterdir()
    ) if args.output_dir.exists() else False
    if resume:
        log.info("Resuming training from latest checkpoint in %s", args.output_dir)
    else:
        log.info("Starting training from scratch ...")
    trainer.train(resume_from_checkpoint=resume)

    log.info("Saving adapter to %s ...", args.output_dir)
    trainer.save_model(str(args.output_dir))
    tok.save_pretrained(str(args.output_dir))

    # Persist run config for reproducibility.
    with open(args.output_dir / "run_args.json", "w") as f:
        json.dump({k: str(v) for k, v in vars(args).items()}, f, indent=2)

    # ---- Merge + push ------------------------------------------------------
    # Under DDP each rank reaches this point with ~8 GB of training state
    # still pinned on its own GPU; if every rank then tries to reload a
    # 16 GB bf16 base for the merge, the GPU OOMs (see v4-postflop's
    # 15547229 crash). Gate the whole merge+push on global-rank 0; let
    # the other ranks exit cleanly (their copy of the LoRA adapter on
    # disk is identical to rank 0's).
    is_rank_zero = int(os.environ.get("RANK", 0)) == 0
    if args.push_to_hub and is_rank_zero:
        merged_dir = args.output_dir.parent / f"{args.output_dir.name}-merged"
        if merged_dir.exists():
            shutil.rmtree(merged_dir)

        # Drop the LoRA-wrapped trainer model from GPU before reloading the base.
        del trainer, model
        torch.cuda.empty_cache()

        _merge_and_push(
            base_model_name=args.base_model,
            adapter_dir=args.output_dir,
            hub_model_id=args.hub_model_id,
            merged_dir=merged_dir,
        )
        log.info("Done. Merged model pushed to https://huggingface.co/%s", args.hub_model_id)
    elif args.push_to_hub:
        log.info("rank %s: skipping merge+push (rank 0 only)",
                 os.environ.get("RANK", "?"))
    else:
        log.info("Done. Adapter saved at %s (re-run with --push-to-hub to publish).",
                 args.output_dir)


if __name__ == "__main__":
    main()
