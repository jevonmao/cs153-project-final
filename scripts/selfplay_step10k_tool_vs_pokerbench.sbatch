#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=sp-step10k-tool-pb
#SBATCH --output=logs/slurm/sp-step10k-tool-pb-%A_%a.out
#SBATCH --array=0-3%2
#
# step10k vs pokerbench WITH the preflop GTO chart routing P0 (step10k).
# Preflop spots get answered by gto_lookup.preflop (HU 200BB ranges); only
# postflop spots go through the LLM. Matches the v4-postflop hybrid pattern
# from EXPERIMENT_LOG.md.
#
# Hypothesis: step10k bleeds preflop EV by being a 77.9%-raise maniac that
# gets pot-bloated by pokerbench, then check-calls postflop. Forcing GTO
# preflop should fix the over-aggression and either improve or expose the
# pure-postflop weakness.
#
# 4 shards × 2000 hands = 8000 total — matches the original step10k-vs-
# pokerbench run for a direct comparison.

HANDS=${HANDS_PER_SHARD:-2000}
S=$SLURM_ARRAY_TASK_ID
SEED=$(( 1300 + S * HANDS ))

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate llm-vs-llm
export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONNOUSERSITE=1
cd /vision/u/jevon/cs153-project
PY=/vision/u/jevon/miniconda3/envs/llm-vs-llm/bin/python

DIR=logs/sp_step10k_tool_vs_pokerbench/shard_$(printf '%03d' "$S")
mkdir -p "$DIR"
echo "shard $S | seed $SEED | hands $HANDS | node $SLURM_JOB_NODELIST"

$PY llm_vs_llm.py \
    --agent0 hf:jevonmao/llama31-8b-poker-mix-v1-step10k \
    --agent1 hf:YiPz/llama3-8b-pokerbench-sft \
    --p0-preflop-tool \
    --hf-8bit --concurrency 4 --prompt-format gtow \
    --num-hands "$HANDS" --seed "$SEED" --checkpoint 50 \
    --output-dir "$DIR"
