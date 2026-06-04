#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:8
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=20:00:00
#SBATCH --job-name=v4-qdora
#SBATCH --output=logs/slurm/v4-qdora-%j.out
#
# v4 QDoRA variant — IDENTICAL config to scripts/train_v4_postflop.sbatch
# except `--use-dora`. Single flag flip isolates DoRA vs plain LoRA as the
# only experimental variable; everything else (data, LR, epochs, eff. batch,
# quantization, eval cadence, early stopping) is byte-identical so the two
# runs are a clean A/B.
#
# DoRA decomposes each pretrained weight into magnitude (a trainable vector)
# and direction (LoRA updates this). Composes with 4-bit quantization (QDoRA)
# on PEFT >= 0.13. ~1.5-2x slower per step than plain LoRA; inference cost is
# unchanged after merge_and_unload(). Wall time bumped to 6h vs LoRA's 4h.
#
# Submit (after svl17 or svl18 frees up):
#   mkdir -p logs/slurm
#   sbatch scripts/train_v4_postflop_qdora.sbatch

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

"${ENV_BIN}/torchrun" \
    --nproc_per_node=8 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:0 \
    researcher-api-client/scripts/train_sft.py \
        --hub-dataset jevonmao/gtow-llama-sft-v3 \
        --postflop-only \
        --output-dir researcher-api-client/outputs/llama3.1-8b-gtow-qdora-v4-postflop-rerun \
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
        --use-dora \
        --seed 42 \
        --push-to-hub \
        --hub-model-id jevonmao/llama31-8b-gtow-qdora-v4-postflop \
        --wandb-project gtow-lora-v4 \
        --wandb-run-name v4-qdora-postflop-8gpu

echo "==== done ===="
