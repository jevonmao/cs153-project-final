#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=poker-v3pbF
#SBATCH --output=logs/slurm/poker-v3pbF-%A_%a.out
#
# v3-vs-PokerBench REDO with the train/inference prompt mismatch patched out
# of llm_vs_llm._gtow_prompt (the standalone "The board is [...]" line that
# never appeared in any training example). This is the pilot that tests
# whether the v3 regression (-122 bb/100 in logs/16_v3_vs_pokerbench/) was
# caused by that OOD prompt shape interacting badly with v3's very-low
# eval_entropy (~0.054) brittleness — see post-mortem notes.
#
# Same sharding pattern as scripts/selfplay_v3_vs_pokerbench.sbatch so the
# per-shard outputs in logs/17_v3_vs_pb_fixedprompt/shard_NNN/ stay
# drop-in-compatible with the existing aggregation tools.
#
# Pilot (8 shards × 2000 = 16,000 hands, enough to confirm or reject the
# fix at high significance):
#
#   mkdir -p logs/slurm logs/17_v3_vs_pb_fixedprompt
#   sbatch --array=0-7 scripts/selfplay_v3_vs_pokerbench_fixedprompt.sbatch
#
# Full 24-shard, 96k-hand run:
#
#   sbatch --array=0-23 --export=ALL,HANDS_PER_SHARD=4000 \
#          scripts/selfplay_v3_vs_pokerbench_fixedprompt.sbatch

HANDS=${HANDS_PER_SHARD:-2000}
S=$SLURM_ARRAY_TASK_ID
SEED=$(( 1300 + S * HANDS ))

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate llm-vs-llm
export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONNOUSERSITE=1
cd /vision/u/jevon/cs153-project
PY=/vision/u/jevon/miniconda3/envs/llm-vs-llm/bin/python
DIR=logs/17_v3_vs_pb_fixedprompt/shard_$(printf '%03d' "$S")
echo "shard $S | seed $SEED | hands $HANDS | node $SLURM_JOB_NODELIST"

$PY llm_vs_llm.py \
--agent0 hf:jevonmao/llama31-8b-gtow-lora-v3 \
--agent1 hf:YiPz/llama3-8b-pokerbench-sft \
--hf-8bit --concurrency 4 --prompt-format gtow \
--num-hands "$HANDS" --seed "$SEED" --checkpoint 50 \
--output-dir "$DIR"
