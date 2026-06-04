#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=v4lora-push
#SBATCH --output=logs/slurm/v4lora-push-%j.out
#
# v4-postflop training completed naturally (eval_loss plateaued at 0.123) but
# the in-process merge+push step crashed with CUDA OOM — all 8 DDP ranks
# tried to reload a 16 GB bf16 base simultaneously on their pinned GPUs.
# (Fix for future runs is in train_sft.py: rank-0-only merge gate.)
# The adapter IS saved correctly at the output dir top level (trainer.save_
# model fires before _merge_and_push), so we can recover by running the
# merge+push standalone on a single GPU.

set -euo pipefail
source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate solver-sft

export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONUNBUFFERED=1

cd /vision/u/jevon/cs153-project

/vision/u/jevon/miniconda3/envs/solver-sft/bin/python \
    researcher-api-client/scripts/merge_and_push_lora_checkpoint.py \
    --adapter-dir researcher-api-client/outputs/llama3.1-8b-gtow-lora-v4-postflop-rerun \
    --hub-model-id jevonmao/llama31-8b-gtow-lora-v4-postflop

echo "==== done ===="
