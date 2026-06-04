#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=poker-v3v2
#SBATCH --output=logs/slurm/poker-v3v2-%A_%a.out
#
# Head-to-head LLM self-play: v3 fine-tune vs v2 fine-tune.
# Same sharding pattern as scripts/selfplay_array.sbatch (the 24-shard
# v2-vs-PokerBench run, logs/13_shards/) so per-shard analysis tools and
# the existing /tmp/analyze_shards.py aggregator just work.
#
# Submit as a job array (24 shards = 96,000 hands at HANDS_PER_SHARD=4000):
#
#   mkdir -p logs/slurm logs/15_v3_vs_v2
#   sbatch --array=0-23 --export=ALL,HANDS_PER_SHARD=4000 \
#          scripts/selfplay_v3_vs_v2.sbatch
#
# Smaller pilot (8 shards × 2000 = 16,000 hands, enough to ballpark the gap):
#
#   sbatch --array=0-7 scripts/selfplay_v3_vs_v2.sbatch
#
# Per-shard seeds are deterministic and disjoint:
#   shard S -> seed = 1300 + S * HANDS_PER_SHARD
# so each shard plays a fresh segment of the same env-seed line that
# powered the v2-vs-PokerBench experiment. Resubmitting an individual
# shard (sbatch --array=18 ...) auto-resumes from hands.jsonl.

HANDS=${HANDS_PER_SHARD:-2000}
S=$SLURM_ARRAY_TASK_ID
SEED=$(( 1300 + S * HANDS ))

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate llm-vs-llm
export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONNOUSERSITE=1
cd /vision/u/jevon/cs153-project
PY=/vision/u/jevon/miniconda3/envs/llm-vs-llm/bin/python
DIR=logs/15_v3_vs_v2/shard_$(printf '%03d' "$S")
echo "shard $S | seed $SEED | hands $HANDS | node $SLURM_JOB_NODELIST"

$PY llm_vs_llm.py \
--agent0 hf:jevonmao/llama31-8b-gtow-lora-v3 \
--agent1 hf:jevonmao/llama31-8b-gtow-lora-v2 \
--hf-8bit --concurrency 4 --prompt-format gtow \
--num-hands "$HANDS" --seed "$SEED" --checkpoint 50 \
--output-dir "$DIR"
