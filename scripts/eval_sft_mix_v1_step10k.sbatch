#!/bin/bash
#SBATCH --job-name=eval-sft-step10k
#SBATCH --partition=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm/eval-sft-step10k-%j.out
#
# Evaluate jevonmao/llama31-8b-poker-mix-v1-step10k (the merged eval-converged
# checkpoint from the sft-mix-v1 run) against the gtow v5 held-out test split.
# Reports per-street + per-position action-type accuracy and aggressive/passive
# direction accuracy. Runs in `direct` mode (no CoT prompt suffix) since the
# test labels are action-only.
#
# Submit from the omniverse login pod:
#   cd /home/jevon/cs153-project
#   sbatch scripts/eval_sft_mix_v1_step10k.sbatch
#
# Optional: also run for base and pokerbench to get a comparison table.
#   MODELS=ours,base,pokerbench sbatch scripts/eval_sft_mix_v1_step10k.sbatch

set -euo pipefail
mkdir -p logs/slurm

export FTMODEL="${FTMODEL:-jevonmao/llama31-8b-poker-mix-v1-step10k}"
export MODELS="${MODELS:-ours}"
export DATASET_REPO="${DATASET_REPO:-jevonmao/poker-sft-mix-v1}"
export TEST_FILE="${TEST_FILE:-/home/jevon/data/sft_mix_v1/test.jsonl}"
export OUT_DIR="${OUT_DIR:-eval/results/sft-mix-v1-step10k}"

srun \
  --container-image='nvcr.io#nvidia/pytorch:24.12-py3' \
  --container-mounts=/home/jevon:/home/jevon,/home/_shared:/home/_shared \
  --container-workdir=/home/jevon/cs153-project \
  --export=ALL,FTMODEL,MODELS,DATASET_REPO,TEST_FILE,OUT_DIR \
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

    mkdir -p "$OUT_DIR"

    # Download v5 test split from Hub (cluster has no SVL filesystem access).
    DATA_DIR=$(dirname "$TEST_FILE")
    mkdir -p "$DATA_DIR"
    if [ ! -f "$TEST_FILE" ]; then
        hf download "$DATASET_REPO" test.jsonl --repo-type=dataset --local-dir "$DATA_DIR"
    fi
    wc -l "$TEST_FILE"

    python eval/gto_dataset_eval_local_models.py \
        --models     "$MODELS" \
        --ftmodel    "$FTMODEL" \
        --test-file  "$TEST_FILE" \
        --out-dir    "$OUT_DIR" \
        --batch-size 16
'

echo "=== eval done — results in $OUT_DIR ==="
