#!/bin/bash
#SBATCH --job-name=eval-step10k-cot
#SBATCH --partition=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/eval-step10k-cot-%j.out
#
# CoT-mode counterpart of eval_sft_mix_v1_step10k.sbatch. Same model, same
# test split, but the system prompt gets the CoT suffix appended (matching
# the sft-mix-v1 CoT training distribution) and the generation budget is
# bumped to 1024 tokens to accommodate reasoning prose before <action>.
#
# Used to A/B the step10k model's direct vs cot mode performance on the
# held-out v5 test set.

set -euo pipefail
mkdir -p logs/slurm

export FTMODEL="${FTMODEL:-jevonmao/llama31-8b-poker-mix-v1-step10k}"
export DATASET_REPO="${DATASET_REPO:-jevonmao/poker-sft-mix-v1}"
export TEST_FILE="${TEST_FILE:-/home/jevon/data/sft_mix_v1/test.jsonl}"
export OUT_DIR="${OUT_DIR:-eval/results/sft-mix-v1-step10k-cot}"
export BATCH_SIZE="${BATCH_SIZE:-4}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
export LIMIT="${LIMIT:-0}"  # 0 = no limit (full test set)

srun \
  --container-image='nvcr.io#nvidia/pytorch:24.12-py3' \
  --container-mounts=/home/jevon:/home/jevon,/home/_shared:/home/_shared \
  --container-workdir=/home/jevon/cs153-project \
  --export=ALL,FTMODEL,DATASET_REPO,TEST_FILE,OUT_DIR,BATCH_SIZE,MAX_NEW_TOKENS,LIMIT \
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

    DATA_DIR=$(dirname "$TEST_FILE")
    mkdir -p "$DATA_DIR" "$OUT_DIR"
    if [ ! -f "$TEST_FILE" ]; then
        hf download "$DATASET_REPO" test.jsonl --repo-type=dataset --local-dir "$DATA_DIR"
    fi
    wc -l "$TEST_FILE"

    LIMIT_ARG=()
    if [ "$LIMIT" != "0" ]; then
        LIMIT_ARG=(--limit "$LIMIT")
    fi
    python eval/gto_dataset_eval_local_models.py \
        --models      ours \
        --ftmodel     "$FTMODEL" \
        --test-file   "$TEST_FILE" \
        --out-dir     "$OUT_DIR" \
        --mode        cot \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --batch-size  "$BATCH_SIZE" \
        "${LIMIT_ARG[@]}"
'

echo "=== eval (cot mode) done — results in $OUT_DIR ==="
