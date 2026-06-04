# Fine-tune Llama-3.1-8B-Instruct on GTO Wizard SFT data

## Context

The repo already collects ~17.8k labelled GTO Wizard decisions and converts them to ShareGPT JSONL via `researcher-api-client/scripts/prepare_training_data.py`. The inference loop in `gtowizard_live_play_local_model.py` currently runs `YiPz/llama3-8b-pokerbench-sft` (a Llama-3-8B SFT). We want to produce our own Llama-3.1-8B-Instruct SFT trained on **our** GTO-labelled data so we can compare against / replace that checkpoint.

**Decisions already made (asked above):**
- Train locally on the RTX 4090 (24 GB), push artifacts to HF Hub.
- Base model: `meta-llama/Meta-Llama-3.1-8B-Instruct`.
- LoRA (not full fine-tune, not QLoRA).

**Data on disk:**
- `researcher-api-client/src/data/training/train.jsonl` — 14,314 examples
- `researcher-api-client/src/data/training/val.jsonl` — 1,779 examples
- `researcher-api-client/src/data/training/test.jsonl` — 1,687 examples
- Each row: `{"conversations": [{"from": "system", ...}, {"from": "human", ...}, {"from": "gpt", "<action>...</action>"}]}`
- Approx 600 tokens per example, ~10.7M tokens total.

**Why these choices:** The dataset is small enough (~14k) and the target sequence is short (`<action>...</action>` ≈ 5–15 tokens). LoRA + completion-only loss is the high-value, low-risk recipe — full FT would need multi-GPU and gives marginal gains at this scale; QLoRA wastes accuracy unless VRAM is tight (it isn't here for LoRA).

## Approach

Add one training script using **TRL's `SFTTrainer` + PEFT LoRA + HF `datasets`**. Re-use the existing JSONL files — no data work needed beyond reformatting ShareGPT keys into the `messages` schema that TRL expects.

### Files to add

1. **`researcher-api-client/scripts/train_sft.py`** — single-file training entrypoint. Mirrors the style of `prepare_training_data.py` (argparse, conda env, runnable as `python scripts/train_sft.py ...`).
2. **`researcher-api-client/scripts/README.md`** — small section documenting both scripts.

### Files to update

- **`researcher-api-client/pyproject.toml`** — add training-only deps under a `[project.optional-dependencies] train = [...]` group so the existing async-client install stays slim:
  - `trl>=0.12`
  - `peft>=0.13`
  - `bitsandbytes>=0.43` (for `paged_adamw_8bit`)
  - `accelerate>=1.0` (already present in `pokerLLM` conda env)
  - `wandb` (optional; gated by env var)
- **`CLAUDE.md`** — append a "Fine-tuning" section pointing at `train_sft.py` and the artifact location.

### `train_sft.py` structure

```python
# Args (with sensible defaults)
--train-file        src/data/training/train.jsonl
--val-file          src/data/training/val.jsonl
--base-model        meta-llama/Meta-Llama-3.1-8B-Instruct
--output-dir        outputs/llama3.1-8b-gtow-lora
--hub-model-id      <user>/llama3.1-8b-gtow-lora    # if --push-to-hub
--epochs            3
--lr                2e-4
--batch-size        1                 # per device
--grad-accum        16                # effective batch = 16
--max-seq-len       1024              # 99th percentile of our prompts is <800 toks
--lora-r            16
--lora-alpha        32
--lora-dropout      0.05
--seed              42
--push-to-hub       (flag)
--wandb-project     pokerLLM-sft      (optional, gated on env)
```

Pipeline inside the script:

1. **Load datasets** via `datasets.load_dataset("json", data_files=...)`. Map each row to TRL's `messages` schema by renaming `from`→`role` (`human`→`user`, `gpt`→`assistant`, `system` stays) and `value`→`content`. Result: `{"messages": [...]}`.
2. **Load tokenizer + model**:
   - `AutoTokenizer.from_pretrained(base_model)` — Llama-3.1 ships a chat template, so no manual template needed.
   - `AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")`.
   - Enable gradient checkpointing.
3. **Attach LoRA** via `peft.LoraConfig` targeting `["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`. `task_type="CAUSAL_LM"`.
4. **`SFTConfig`** (TRL):
   - `bf16=True`, `gradient_checkpointing=True`, `optim="paged_adamw_8bit"`.
   - `lr_scheduler_type="cosine"`, `warmup_ratio=0.03`.
   - `assistant_only_loss=True` (TRL ≥0.12 masks everything except assistant content — critical because our completions are tiny compared to prompts).
   - `eval_strategy="steps"`, `eval_steps=200`, `save_strategy="steps"`, `save_steps=200`, `load_best_model_at_end=True`, `metric_for_best_model="eval_loss"`.
   - `logging_steps=20`, `report_to=["wandb"] if wandb else ["none"]`.
   - `push_to_hub=args.push_to_hub`, `hub_model_id=args.hub_model_id`, `hub_strategy="checkpoint"`.
5. **`SFTTrainer(model, args=cfg, train_dataset=..., eval_dataset=..., processing_class=tokenizer, peft_config=...)`** → `trainer.train()` → `trainer.save_model()` → optional `trainer.push_to_hub()`.

### Inference compatibility

`gtowizard_live_play_local_model.py:34` lets the model be overridden via `--model`. After training:
- Local: `python gtowizard_live_play_local_model.py --model outputs/llama3.1-8b-gtow-lora` (the LoRA-merged or adapter-loaded checkpoint).
- Hub: `python gtowizard_live_play_local_model.py --model <user>/llama3.1-8b-gtow-lora`.

The system prompt in `gtowizard_live_play_local_model.py:40` matches the training data's system prompt verbatim, and we already verified the human prompt is produced by `format_prompt()` in both pipelines — so train/inference parity holds.

To make `gtowizard_live_play_local_model.py` work with a LoRA *adapter* repo (not a merged model), we may need either:
- (a) Merge the adapter into the base before pushing (`model.merge_and_unload()` then `push_to_hub`) — simplest, larger upload (~16 GB), but `AutoModelForCausalLM.from_pretrained` just works.
- (b) Push adapter-only and update `gtowizard_live_play_local_model.py` to detect adapter configs and load with `peft.PeftModel.from_pretrained`.

Plan defaults to **(a) merge before push** — keeps `gtowizard_live_play_local_model.py` untouched.

## VRAM budget on the RTX 4090

- Base 8B in bf16: ~16 GB
- LoRA adapters (r=16, ~7 modules): ~50 MB
- Optimizer state (paged AdamW 8-bit, LoRA-only): ~150 MB
- Activations at `max_seq_len=1024`, batch=1, with gradient checkpointing: ~3–4 GB
- **Total: ~20–21 GB** — fits with ~3 GB headroom.

If OOM, fallbacks: drop `max_seq_len` to 768, or switch base load to 4-bit (`load_in_4bit=True`) — both single-line changes.

## Critical files referenced

- `/home/jevon/projects/cs153-project/researcher-api-client/scripts/prepare_training_data.py` — already produces the training JSONLs in ShareGPT format.
- `/home/jevon/projects/cs153-project/researcher-api-client/src/data/training/{train,val,test}.jsonl` — input.
- `/home/jevon/projects/cs153-project/researcher-api-client/src/data/training/stats.json` — sanity stats.
- `/home/jevon/projects/cs153-project/gtowizard_live_play_local_model.py` (lines 34, 40, 764–809) — downstream consumer; `--model` flag and system prompt already wired.
- `/home/jevon/projects/cs153-project/researcher-api-client/pyproject.toml` — extend with `train` extras.

## Verification

1. **Smoke test (~5 min):**
   ```bash
   conda activate pokerLLM
   cd researcher-api-client
   python scripts/train_sft.py \
       --epochs 1 --max-steps 20 --eval-steps 10 --save-steps 10 \
       --output-dir /tmp/sft-smoke
   ```
   Expect: training loss decreasing, eval loss reported, checkpoint saved. No CUDA OOM.

2. **Full run (~6–10 hr on the 4090):**
   ```bash
   python scripts/train_sft.py \
       --output-dir outputs/llama3.1-8b-gtow-lora \
       --push-to-hub --hub-model-id <user>/llama3.1-8b-gtow-lora
   ```
   Expect: ~14,314 ex × 3 epochs / effective-batch 16 = ~2,684 steps. Eval loss should drop meaningfully (raw Llama-3.1 has no concept of our `<action>` schema yet).

3. **Functional eval against the existing benchmark:**
   ```bash
   python gtowizard_live_play_local_model.py --model outputs/llama3.1-8b-gtow-lora --concurrency 1
   # let it play ~50 hands, then check HUNL200BB.log for bb/100 and aivat
   ```
   Compare with a baseline run of `YiPz/llama3-8b-pokerbench-sft`. Our model should be in the same order of magnitude (and ideally better, since it's trained on real GTO Wizard decisions).

4. **Train/inference parity check:** open `outputs/llama3.1-8b-gtow-lora/tokenizer_config.json` and confirm chat template matches Llama-3.1's default; assert that one row of `train.jsonl` re-tokenised via the same template tokenises identically to what `gtowizard_live_play_local_model.py` constructs at inference for the same `GameServiceResponse`.
