#!/bin/bash
#SBATCH --account=vision
#SBATCH --partition=svl
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=a1-hybrid-eval
#SBATCH --output=logs/slurm/a1-hybrid-eval-%j.out
#SBATCH --error=logs/slurm/a1-hybrid-eval-%j.err
#
# A1 full-test-set eval of the postflop-only v4 model + preflop GTO tool.
# Preflop decisions route through a model-emitted tool call -> gto_lookup chart;
# postflop decisions use the model's native <action>. Scored on the same
# training_v3/test.jsonl (3,201 decisions) as the historical A1 table.
#
#   sbatch scripts/eval_a1_hybrid.sbatch

set -euo pipefail

MODEL="${MODEL:-jevonmao/llama31-8b-gtow-lora-v4-postflop}"
TAG="${TAG:-a1_hybrid_v4_lora}"
BATCH="${BATCH:-16}"
PY=/vision/u/jevon/miniconda3/envs/solver-sft/bin/python

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs/slurm eval/results

echo "==== SLURM job $SLURM_JOB_ID on $(hostname) ===="
echo "model=$MODEL tag=$TAG batch=$BATCH"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

"$PY" eval/eval_a1_hybrid.py \
    --model "$MODEL" \
    --tag "$TAG" \
    --test-file researcher-api-client/src/data/training_v3/test.jsonl \
    --batch-size "$BATCH"

echo "==== done ===="
