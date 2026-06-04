#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=v4-merge-push
#SBATCH --output=logs/slurm/v4-merge-push-%j.out
#
# Publish the best partial-training checkpoints from today's TIMED-OUT v4
# runs to HF Hub. Both v4-postflop (LoRA) and v4-qdora (QDoRA) hit walltime
# before train() returned, so their end-of-train merge+push never ran.
#
# Each checkpoint is published under a `-stepN` suffix so the canonical
# names (jevonmao/llama31-8b-gtow-{lora,qdora}-v4-postflop) stay free for
# the resubmitted, longer-walltime runs to overwrite.
#
# One job, two sequential merges + pushes — both fit easily in 45 min on
# a single TitanRTX.

set -euo pipefail

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate solver-sft

export HF_HOME=/vision/u/jevon/.cache/huggingface
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export PYTHONUNBUFFERED=1

cd /vision/u/jevon/cs153-project

PY=/vision/u/jevon/miniconda3/envs/solver-sft/bin/python

# Best LoRA partial (eval_loss 0.1331 at step 1050, epoch 1.03)
$PY researcher-api-client/scripts/merge_and_push_lora_checkpoint.py \
    --adapter-dir researcher-api-client/outputs/llama3.1-8b-gtow-lora-v4-postflop/checkpoint-1050 \
    --hub-model-id jevonmao/llama31-8b-gtow-lora-v4-postflop-step1050

# Best QDoRA partial (eval_loss 0.1461 at step 750, epoch 0.74 — still improving)
$PY researcher-api-client/scripts/merge_and_push_lora_checkpoint.py \
    --adapter-dir researcher-api-client/outputs/llama3.1-8b-gtow-qdora-v4-postflop/checkpoint-750 \
    --hub-model-id jevonmao/llama31-8b-gtow-qdora-v4-postflop-step750

echo "==== done ===="
