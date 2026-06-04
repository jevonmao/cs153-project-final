#!/bin/bash
#SBATCH --job-name=sp-step10k-pb
#SBATCH --partition=medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%4
#SBATCH --output=logs/slurm/sp-step10k-pb-%A_%a.out
#
# Head-to-head LLM self-play: jevonmao/llama31-8b-poker-mix-v1-step10k vs
# YiPz/llama3-8b-pokerbench-sft. 4-shard array × 2000 hands = 8000 total,
# matching the shard layout in scripts/selfplay_v3_vs_pokerbench.sbatch so
# the bb/100 result can be read against B4 (v3 -73.2) and B5 aggregate
# (v2 +19.4) in EXPERIMENT_LOG.md.
#
# Per-shard seed = 1300 + S * 2000 (same as the v3 vs pokerbench shards,
# so identical env-deals are dealt). P0 = our model, P1 = pokerbench.
#
# Submit:
#   cd /home/jevon/cs153-project
#   sbatch scripts/selfplay_step10k_vs_pokerbench.sbatch

set -euo pipefail
mkdir -p logs/slurm

HANDS=${HANDS_PER_SHARD:-2000}
S=$SLURM_ARRAY_TASK_ID
SEED=$(( 1300 + S * HANDS ))

export HANDS S SEED

srun \
  --container-image='nvcr.io#nvidia/pytorch:24.12-py3' \
  --container-mounts=/home/jevon:/home/jevon,/home/_shared:/home/_shared \
  --container-workdir=/home/jevon/cs153-project \
  --export=ALL,HANDS,S,SEED \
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

    DIR=logs/sp_step10k_vs_pokerbench/shard_$(printf "%03d" "$S")
    mkdir -p "$DIR"
    echo "shard $S | seed $SEED | hands $HANDS | node $SLURM_JOB_NODELIST"

    python llm_vs_llm.py \
        --agent0 hf:jevonmao/llama31-8b-poker-mix-v1-step10k \
        --agent1 hf:YiPz/llama3-8b-pokerbench-sft \
        --hf-8bit --concurrency 4 --prompt-format gtow \
        --num-hands "$HANDS" --seed "$SEED" --checkpoint 50 \
        --output-dir "$DIR"
'

echo "=== shard $S done ==="
