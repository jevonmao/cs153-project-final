#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=preflop-ranges
#SBATCH --array=0-9
#SBATCH --output=logs/slurm/preflop-ranges-%A_%a.out
#
# Multi-pass sampling of the v4-postflop model's implicit preflop ranges,
# sharded across the array. Each task samples ~84 of the 845 (spot, cell)
# work items on one GPU and writes a partial JSON. Merge + plot happens
# locally (cluster has no matplotlib). See plan + scripts/plot_model_ranges.py.
#
# Submit (from a SLURM host, e.g. via `ssh -J SCDT SC`):
#   cd /vision/u/jevon/cs153-project
#   mkdir -p logs/slurm logs/eval/range_charts_model
#   sbatch scripts/extract_model_preflop_ranges.sbatch

set -euo pipefail

NUM_SHARDS="${NUM_SHARDS:-10}"
SAMPLES="${SAMPLES:-20}"
TEMPERATURE="${TEMPERATURE:-1.0}"
MODEL="${MODEL:-jevonmao/llama31-8b-gtow-lora-v4-postflop}"
# prompt-batch x samples = concurrent sequences per generate(). Keep small:
# the ~360-token prompt KV-cache is duplicated `samples` times, so 8x20=160
# OOMs a 24GB titanrtx. 2x20=40 seqs (~3.6GB KV + 16GB bf16 model) fits.
PROMPT_BATCH="${PROMPT_BATCH:-2}"

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate llm-vs-llm
export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /vision/u/jevon/cs153-project
mkdir -p logs/eval/range_charts_model
PY=/vision/u/jevon/miniconda3/envs/llm-vs-llm/bin/python

echo "shard $SLURM_ARRAY_TASK_ID/$NUM_SHARDS | node $SLURM_JOB_NODELIST | model $MODEL"

$PY scripts/extract_model_preflop_ranges.py \
    --model "$MODEL" \
    --samples "$SAMPLES" \
    --temperature "$TEMPERATURE" \
    --num-shards "$NUM_SHARDS" \
    --shard-id "$SLURM_ARRAY_TASK_ID" \
    --prompt-batch "$PROMPT_BATCH" \
    --out "logs/eval/range_charts_model/partial_${SLURM_ARRAY_TASK_ID}.json"

echo "==== shard $SLURM_ARRAY_TASK_ID done ===="
