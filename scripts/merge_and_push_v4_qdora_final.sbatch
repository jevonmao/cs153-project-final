#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=v4qdora-push
#SBATCH --output=logs/slurm/v4qdora-push-%j.out
#
# v4-qdora's in-process merge+push will OOM (same multi-rank base reload
# bug as v4-postflop's 15547229). Submit this with
#     sbatch --dependency=afterany:<v4-qdora-jobid> merge_and_push_v4_qdora_final.sbatch
# so it runs as soon as v4-qdora exits — success or OOM — and recovers
# the adapter that train_sft.py has already saved at the output-dir top
# level via trainer.save_model().

set -euo pipefail
source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate solver-sft

export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONUNBUFFERED=1

cd /vision/u/jevon/cs153-project

ADAPTER_DIR=researcher-api-client/outputs/llama3.1-8b-gtow-qdora-v4-postflop-rerun

# Sanity check: did training actually get far enough to write a top-level
# adapter? If not, fall back to the highest-step checkpoint subdir.
if [ ! -f "$ADAPTER_DIR/adapter_model.safetensors" ]; then
    echo "WARN: no top-level adapter under $ADAPTER_DIR — using highest checkpoint instead"
    LATEST=$(ls -d "$ADAPTER_DIR"/checkpoint-* 2>/dev/null | sort -V | tail -1)
    if [ -z "$LATEST" ]; then
        echo "FATAL: no checkpoints either; nothing to push" >&2
        exit 1
    fi
    ADAPTER_DIR="$LATEST"
    echo "Using $ADAPTER_DIR"
fi

/vision/u/jevon/miniconda3/envs/solver-sft/bin/python \
    researcher-api-client/scripts/merge_and_push_lora_checkpoint.py \
    --adapter-dir "$ADAPTER_DIR" \
    --hub-model-id jevonmao/llama31-8b-gtow-qdora-v4-postflop

echo "==== done ===="
