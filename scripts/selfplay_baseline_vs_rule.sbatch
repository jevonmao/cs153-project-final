#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=sp-rule
#SBATCH --output=logs/slurm/sp-rule-%A_%a.out
#
# Companion to scripts/selfplay_step10k_vs_rule.sbatch (omniverse). Runs
# the same rule-opponent sanity matchups against either pokerbench-8B
# or base Llama-3.1-8B as Player 0 — giving us comparable numbers for
# baseline behavior vs random/fold/allin opponents.
#
# Submitted on the SVL cluster (titanrtx, 24 GB → --hf-8bit).
#
# Submit (one matchup at a time):
#   P0_MODEL=YiPz/llama3-8b-pokerbench-sft RULE_MODE=random \
#     sbatch --array=0-3%2 scripts/selfplay_baseline_vs_rule.sbatch
#   P0_MODEL=YiPz/llama3-8b-pokerbench-sft RULE_MODE=fold   \
#     sbatch --array=0-3%2 scripts/selfplay_baseline_vs_rule.sbatch
#   P0_MODEL=YiPz/llama3-8b-pokerbench-sft RULE_MODE=allin  \
#     sbatch --array=0-3%2 scripts/selfplay_baseline_vs_rule.sbatch
#   P0_MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct RULE_MODE=random \
#     sbatch --array=0-3%2 scripts/selfplay_baseline_vs_rule.sbatch
#   ...

HANDS=${HANDS_PER_SHARD:-1000}
S=$SLURM_ARRAY_TASK_ID
SEED=$(( 1300 + S * HANDS ))
P0_MODEL=${P0_MODEL:?must set P0_MODEL env var}
RULE_MODE=${RULE_MODE:-random}

# Tag a slug for output directory and job log readability
P0_SLUG=$(echo "$P0_MODEL" | sed 's|.*/||; s|[^a-zA-Z0-9]|_|g')

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate llm-vs-llm
export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONNOUSERSITE=1
cd /vision/u/jevon/cs153-project
PY=/vision/u/jevon/miniconda3/envs/llm-vs-llm/bin/python

DIR=logs/sp_${P0_SLUG}_vs_${RULE_MODE}/shard_$(printf '%03d' "$S")
mkdir -p "$DIR"
echo "P0=$P0_MODEL  rule=$RULE_MODE  shard $S  seed $SEED  hands $HANDS  node $SLURM_JOB_NODELIST"

$PY llm_vs_llm.py \
    --agent0 "hf:$P0_MODEL" \
    --agent1 "rule:$RULE_MODE" \
    --hf-8bit --concurrency 4 --prompt-format gtow \
    --num-hands "$HANDS" --seed "$SEED" --checkpoint 50 \
    --output-dir "$DIR"
