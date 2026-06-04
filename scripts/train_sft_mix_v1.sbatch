#!/bin/bash
#SBATCH --job-name=sft-mix-v1
#SBATCH --partition=medium
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/sft-mix-v1-%j.out
#
# Llama-3.1-8B-Instruct + LoRA (r=128, α=256) SFT on the 4-way mix:
#   A_cot + A_direct + B_cot(filtered) + B_direct  ≈ 630k records.
#
# 4× H100 80GB DDP via torchrun. Effective batch 32 = 4 ranks × per_device 8.
# Wall ~1-1.5h.
#
# Runs on the omniverse H100 cluster (separate from SVL; kubectl-based).
# Dataset is pulled from HF Hub since omniverse and SVL don't share storage.
# Final merged model is pushed to jevonmao/llama31-8b-poker-mix-v1.
#
# Pre-req on the login pod (one-time, as user `jevon`):
#   hf auth login        # write scope; pull dataset + push merged model
#   wandb login          # logging
#
# Submit from the omniverse login pod (as `jevon`):
#   cd /home/jevon/cs153-project
#   sbatch scripts/train_sft_mix_v1.sbatch
#
# Optional overrides:
#   DATASET_REPO=jevonmao/poker-sft-mix-v1   HUB_MODEL_ID=jevonmao/llama31-8b-poker-mix-v1
#   sbatch scripts/train_sft_mix_v1.sbatch

set -euo pipefail
mkdir -p logs/slurm

export DATASET_REPO="${DATASET_REPO:-jevonmao/poker-sft-mix-v1}"
export HUB_MODEL_ID="${HUB_MODEL_ID:-jevonmao/llama31-8b-poker-mix-v1}"

# Tokens come from ~/.cache/huggingface/token and ~/.netrc on the login pod;
# bind-mount the home dir into the container so the same files are reachable.
srun \
  --container-image='nvcr.io#nvidia/pytorch:24.12-py3' \
  --container-mounts=/home/jevon:/home/jevon,/home/_shared:/home/_shared \
  --container-workdir=/home/jevon/cs153-project \
  --export=ALL,DATASET_REPO,HUB_MODEL_ID \
  bash -lc '
    set -euo pipefail

    # NGC pytorch:24.12 ships torch 2.6.0a0 (pre-release); transformers>=4.46
    # imports torch._dynamo._trace_wrapped_higher_order_op.TransformGetItemToIndex
    # which only exists in stable torch 2.6+. Pin transformers to 4.45.x to
    # stay compatible with the NGC torch alpha (verified job 544 failure).
    pip install --quiet --no-cache-dir \
        "transformers>=4.45,<4.46" "trl>=0.11,<0.12" "peft>=0.13,<0.15" \
        "bitsandbytes>=0.44" "accelerate>=1.0,<1.2" "datasets>=3.0" "wandb" \
        "huggingface_hub>=0.25"

    # /home/_shared/models is READ-ONLY per cluster docs; use the user home
    # as primary HF_HOME (writable) and add the shared cache as a read-only
    # fallback so a pre-downloaded base model gets reused if present.
    # Container runs as root by default, so HOME=/root and tools like wandb
    # look at /root/.netrc. Point HOME at the bind-mounted user home so the
    # `wandb login` and `hf auth login` credentials saved there work.
    export HOME=/home/jevon
    export HF_HOME=/home/jevon/.cache/huggingface
    export HF_HUB_CACHE=/home/jevon/.cache/huggingface/hub
    export HF_DATASETS_CACHE=/home/jevon/.cache/hf_datasets
    mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"
    export TRANSFORMERS_VERBOSITY=info
    export TOKENIZERS_PARALLELISM=false
    export NCCL_DEBUG=WARN
    export NCCL_P2P_LEVEL=NVL
    export NCCL_NVLS_ENABLE=1
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export WANDB_PROJECT=cs153-sft
    # hf + wandb read tokens from the bind-mounted /home/jevon — no env vars.

    # ---- Pull dataset from Hub to local disk so train_sft.py reads JSONL ----
    DATA_DIR=/home/jevon/data/sft_mix_v1
    mkdir -p "$DATA_DIR"
    hf download "$DATASET_REPO" train.jsonl val.jsonl \
        --repo-type=dataset \
        --local-dir "$DATA_DIR"

    ls -la "$DATA_DIR"
    wc -l "$DATA_DIR"/train.jsonl "$DATA_DIR"/val.jsonl

    OUTDIR=/home/jevon/checkpoints/sft-mix-v1
    mkdir -p "$OUTDIR"

    # paged_adamw_8bit cannot reliably deserialize its own optimizer state
    # (job 625 crashed on this). For resume runs, drop optimizer.pt, scheduler.pt
    # and the per-rank RNG state from the latest checkpoint so the trainer
    # rebuilds them from scratch. trainer_state.json is preserved so step count
    # and resume bookkeeping survive — only the optimizer momentum buffers
    # are zeroed, which the model recovers from within ~50 steps.
    # Match only `checkpoint-<digits>` (no suffix) — avoids picking up sibling
    # dirs like `checkpoint-10000-immortal` (snapshot for the parallel merge job).
    # Shell globs would still grab the immortal one since `*` is greedy, so
    # post-filter with a strict regex.
    LATEST_CKPT=$(ls -d "$OUTDIR"/checkpoint-* 2>/dev/null | grep -E "/checkpoint-[0-9]+$" | sort -V | tail -1 || true)
    if [ -n "$LATEST_CKPT" ]; then
        echo "Clearing optimizer/scheduler/rng state in $LATEST_CKPT for clean paged_adamw_8bit resume"
        rm -fv "$LATEST_CKPT"/optimizer.pt "$LATEST_CKPT"/scheduler.pt "$LATEST_CKPT"/rng_state_*.pth
    fi

    torchrun --standalone --nnodes=1 --nproc_per_node=4 \
      researcher-api-client/scripts/train_sft.py \
        --train-file "$DATA_DIR/train.jsonl" \
        --val-file   "$DATA_DIR/val.jsonl" \
        --base-model meta-llama/Meta-Llama-3.1-8B-Instruct \
        --output-dir "$OUTDIR" \
        --bf16-base \
        \
        --lora-r 128 --lora-alpha 256 --lora-dropout 0.05 \
        \
        --epochs 1 \
        --batch-size 8 --grad-accum 1 \
        --max-seq-len 2048 \
        --lr 2e-4 --warmup-ratio 0.02 \
        \
        --eval-steps 2000 --save-steps 2000 \
        --logging-steps 25 \
        --early-stopping-patience 3 \
        \
        --wandb-project cs153-sft --wandb-run-name sft-mix-v1 \
        \
        --push-to-hub --hub-model-id "$HUB_MODEL_ID"
'

echo "=== job done, merged checkpoint pushed to $HUB_MODEL_ID ==="
