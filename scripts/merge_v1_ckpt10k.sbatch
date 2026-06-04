#!/bin/bash
#SBATCH --job-name=merge-v1-step10k
#SBATCH --partition=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/merge-v1-step10k-%j.out
#
# Merge LoRA checkpoint-10000 into Llama-3.1-8B-Instruct and push to
# jevonmao/llama31-8b-poker-mix-v1-step10k. Ships a usable model from the
# converged eval-loss checkpoint (0.0873 at step 10000) while a longer
# resume-training job (train_sft_mix_v1.sbatch) runs in parallel.
#
# The source checkpoint is snapshotted to checkpoint-10000-immortal before
# this job starts (see submit script) so the parallel training job can
# safely prune the original.
#
# Submit from the omniverse login pod:
#   cp -r /home/jevon/checkpoints/sft-mix-v1/checkpoint-10000 \
#         /home/jevon/checkpoints/sft-mix-v1/checkpoint-10000-immortal
#   sbatch scripts/merge_v1_ckpt10k.sbatch

set -euo pipefail
mkdir -p logs/slurm

export ADAPTER_DIR="${ADAPTER_DIR:-/home/jevon/checkpoints/sft-mix-v1/checkpoint-10000-immortal}"
export MERGED_DIR="${MERGED_DIR:-/home/jevon/checkpoints/sft-mix-v1/merged-step10k}"
export HUB_MODEL_ID="${HUB_MODEL_ID:-jevonmao/llama31-8b-poker-mix-v1-step10k}"
export BASE_MODEL="${BASE_MODEL:-meta-llama/Meta-Llama-3.1-8B-Instruct}"

srun \
  --container-image='nvcr.io#nvidia/pytorch:24.12-py3' \
  --container-mounts=/home/jevon:/home/jevon,/home/_shared:/home/_shared \
  --container-workdir=/home/jevon/cs153-project \
  --export=ALL,ADAPTER_DIR,MERGED_DIR,HUB_MODEL_ID,BASE_MODEL \
  bash -lc '
    set -euo pipefail

    pip install --quiet --no-cache-dir \
        "transformers>=4.45,<4.46" "peft>=0.13,<0.15" \
        "accelerate>=1.0,<1.2" "huggingface_hub>=0.25"

    export HOME=/home/jevon
    export HF_HOME=/home/jevon/.cache/huggingface
    export HF_HUB_CACHE=/home/jevon/.cache/huggingface/hub
    export TRANSFORMERS_VERBOSITY=info
    export TOKENIZERS_PARALLELISM=false

    python scripts/merge_lora_and_push.py \
        --base-model    "$BASE_MODEL" \
        --adapter-dir   "$ADAPTER_DIR" \
        --merged-dir    "$MERGED_DIR" \
        --hub-model-id  "$HUB_MODEL_ID"
'

echo "=== merge job complete: $HUB_MODEL_ID ==="
