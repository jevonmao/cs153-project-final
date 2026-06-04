#!/bin/bash
#SBATCH --account=vision
#SBATCH --partition=svl
#SBATCH --job-name=pokerbench-base
#SBATCH --gres=gpu:1
#SBATCH --constraint=24G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/pokerbench-base-%j.out
#SBATCH --error=logs/slurm/pokerbench-base-%j.err

# Evaluate base (non-fine-tuned) Llama 3.1 8B Instruct against GTO Wizard.
# Submit from the repo root:
#   mkdir -p logs/slurm
#   sbatch --export=ALL,RESEARCHER_API_KEY=$RESEARCHER_API_KEY,HF_TOKEN=$HF_TOKEN \
#          scripts/eval_base.sbatch
#
# Tune NUM_HANDS / CONCURRENCY below as needed.

set -euo pipefail

NUM_HANDS="${NUM_HANDS:-2000}"
CONCURRENCY="${CONCURRENCY:-4}"
TEMPERATURE="${TEMPERATURE:-0.1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"

echo "==== SLURM job $SLURM_JOB_ID on $(hostname) ===="
echo "GPU(s): ${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || true

# Activate the project conda env (CLAUDE.md: pokerLLM, Python 3.11)
# Falls back to `module load` style activation if conda init isn't sourced.
if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate pokerLLM
else
    echo "WARN: conda not found on PATH; relying on system python" >&2
fi

cd "$SLURM_SUBMIT_DIR"

: "${RESEARCHER_API_KEY:?must be set (use --export=ALL,RESEARCHER_API_KEY=...)}"

python gtowizard_live_play_base_model.py \
    --max-hands "$NUM_HANDS" \
    --concurrency "$CONCURRENCY" \
    --temperature "$TEMPERATURE" \
    --max-new-tokens "$MAX_NEW_TOKENS"

echo "==== done ===="
