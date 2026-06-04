#!/bin/bash
#SBATCH --job-name=sp-step10k-rule
#SBATCH --partition=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --array=0-3%2
#SBATCH --output=logs/slurm/sp-step10k-rule-%A_%a.out
#
# Sanity-check self-play: step10k vs a deterministic rule-based opponent
# (no LLM on the villain side, only step10k uses a GPU). Set RULE_MODE to
# one of: random | fold | allin | check_call.
#
# 4-shard array × 1000 hands = 4000 total. %2 throttle so it co-exists
# with other in-flight 1-GPU eval jobs under the 4-GPU cap.
#
# Submit:
#   RULE_MODE=random sbatch scripts/selfplay_step10k_vs_rule.sbatch
#   RULE_MODE=fold   sbatch scripts/selfplay_step10k_vs_rule.sbatch
#   RULE_MODE=allin  sbatch scripts/selfplay_step10k_vs_rule.sbatch

set -euo pipefail
mkdir -p logs/slurm

HANDS=${HANDS_PER_SHARD:-1000}
S=$SLURM_ARRAY_TASK_ID
SEED=$(( 1300 + S * HANDS ))
RULE_MODE=${RULE_MODE:-random}

export HANDS S SEED RULE_MODE

srun \
  --container-image='nvcr.io#nvidia/pytorch:24.12-py3' \
  --container-mounts=/home/jevon:/home/jevon,/home/_shared:/home/_shared \
  --container-workdir=/home/jevon/cs153-project \
  --export=ALL,HANDS,S,SEED,RULE_MODE \
  bash -lc '
    set -euo pipefail

    pip install --quiet --no-cache-dir \
        "transformers>=4.45,<4.46" "peft>=0.13,<0.15" \
        "accelerate>=1.0,<1.2" "bitsandbytes>=0.44" \
        "huggingface_hub>=0.25" rlcard treys tqdm tenacity httpx

    export HOME=/home/jevon
    export HF_HOME=/home/jevon/.cache/huggingface
    export HF_HUB_CACHE=/home/jevon/.cache/huggingface/hub
    export TRANSFORMERS_VERBOSITY=info
    export TOKENIZERS_PARALLELISM=false

    DIR=logs/sp_step10k_vs_${RULE_MODE}/shard_$(printf "%03d" "$S")
    mkdir -p "$DIR"
    echo "shard $S | seed $SEED | hands $HANDS | rule=$RULE_MODE | node $SLURM_JOB_NODELIST"

    python llm_vs_llm.py \
        --agent0 hf:jevonmao/llama31-8b-poker-mix-v1-step10k \
        --agent1 rule:$RULE_MODE \
        --hf-8bit --concurrency 4 --prompt-format gtow \
        --num-hands "$HANDS" --seed "$SEED" --checkpoint 50 \
        --output-dir "$DIR"
'

echo "=== shard $S done (rule=$RULE_MODE) ==="
