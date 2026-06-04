#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=poker-v3pb
#SBATCH --output=logs/slurm/poker-v3pb-%A_%a.out
#
# Head-to-head LLM self-play: v3 fine-tune vs PokerBench-SFT baseline.
# Apples-to-apples replacement for the 24-shard v2-vs-PokerBench run in
# logs/13_shards/ — same seeds, same hand count, same opponent — only
# the P0 model swaps from v2 -> v3. Lets us read v3's gain directly off
# the +19.4 bb/100 v2 result by comparing the two bb/100 numbers.
#
# Submit as a job array (24 shards = 96,000 hands at HANDS_PER_SHARD=4000):
#
#   mkdir -p logs/slurm logs/16_v3_vs_pokerbench
#   sbatch --array=0-23 --export=ALL,HANDS_PER_SHARD=4000 \
#          scripts/selfplay_v3_vs_pokerbench.sbatch
#
# Smaller pilot (8 shards × 2000 = 16,000 hands):
#
#   sbatch --array=0-7 scripts/selfplay_v3_vs_pokerbench.sbatch
#
# Per-shard seeds match selfplay_array.sbatch (1300 + S * HANDS), so
# shard N here plays the exact same env-seed range as shard N of the v2
# run — the bb/100 comparison is on identical hands.

HANDS=${HANDS_PER_SHARD:-2000}
S=$SLURM_ARRAY_TASK_ID
SEED=$(( 1300 + S * HANDS ))

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate llm-vs-llm
export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONNOUSERSITE=1
cd /vision/u/jevon/cs153-project
PY=/vision/u/jevon/miniconda3/envs/llm-vs-llm/bin/python
DIR=logs/16_v3_vs_pokerbench/shard_$(printf '%03d' "$S")
echo "shard $S | seed $SEED | hands $HANDS | node $SLURM_JOB_NODELIST"

$PY llm_vs_llm.py \
--agent0 hf:jevonmao/llama31-8b-gtow-lora-v3 \
--agent1 hf:YiPz/llama3-8b-pokerbench-sft \
--hf-8bit --concurrency 4 --prompt-format gtow \
--num-hands "$HANDS" --seed "$SEED" --checkpoint 50 \
--output-dir "$DIR"
