#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:8
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --job-name=v4-postflop
#SBATCH --output=logs/slurm/v4-postflop-%j.out
#
# v4 QLoRA — postflop-only retrain from base Llama-3.1-8B-Instruct on the
# corrected GTOW dataset. Single-node 8-GPU DDP via accelerate.
#
# Parameter choices (justified against v2 / v3 training logs — see
# trainer_state.json for v3 at outputs/llama3.1-8b-gtow-lora-v3/):
#   - postflop only         : LLM doesn't need preflop (range chart handles it)
#   - 2 epochs              : v3 best eval_loss at step 3000/4797 (epoch 1.88)
#   - lr 1e-4               : halved vs v3's 2e-4; anti-overshoot margin
#   - eval/save_steps 50    : 50 sample points vs v3's 10 — catch optimum
#                             precisely (v3's coarse 500-step intervals
#                             aliased near the true optimum)
#   - early stop patience 5 : stop ~250 steps past optimum, saving the
#                             ~30% wasted compute v3 burned past step 3000
#   - eff batch 16          : 8 GPUs * batch 1 * grad_accum 2 = 16,
#                             matches v2/v3 effective batch
#   - 4-bit NF4 QLoRA       : same memory recipe v2 used to win +19 bb/100
#
# Estimated wall: training ~1.4h + eval ~1.25h = ~2.7h (with early stopping
# possibly ~1.5-2h if eval plateaus by epoch 1.5).
#
# Submit:
#   mkdir -p logs/slurm
#   sbatch scripts/train_v4_postflop.sbatch

set -euo pipefail

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate solver-sft

export HF_HOME=/vision/u/jevon/.cache/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=1
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

cd /vision/u/jevon/cs153-project

echo "==== SLURM job $SLURM_JOB_ID on $SLURM_JOB_NODELIST ===="
nvidia-smi -L

ENV_BIN=/vision/u/jevon/miniconda3/envs/solver-sft/bin
${ENV_BIN}/python -c "import torch, transformers, peft, trl, datasets, bitsandbytes, wandb; print('deps OK')"

# Single-node DDP via torchrun. nproc_per_node=8 matches the 8 TitanRTX
# allocated; each rank loads its own copy of the 4-bit base + LoRA adapters
# (train_sft.py auto-pins to LOCAL_RANK when present).
"${ENV_BIN}/torchrun" \
    --nproc_per_node=8 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    researcher-api-client/scripts/train_sft.py \
        --hub-dataset jevonmao/gtow-llama-sft-v3 \
        --postflop-only \
        --output-dir researcher-api-client/outputs/llama3.1-8b-gtow-lora-v4-postflop-rerun \
        --epochs 2 \
        --lr 1e-4 \
        --batch-size 1 \
        --grad-accum 2 \
        --max-seq-len 1024 \
        --lora-r 16 \
        --lora-alpha 32 \
        --eval-steps 100 \
        --save-steps 100 \
        --logging-steps 10 \
        --early-stopping-patience 5 \
        --seed 42 \
        --push-to-hub \
        --hub-model-id jevonmao/llama31-8b-gtow-lora-v4-postflop \
        --wandb-project gtow-lora-v4 \
        --wandb-run-name v4-postflop-8gpu

echo "==== done ===="
