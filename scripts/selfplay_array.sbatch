#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --gres=gpu:titanrtx:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=poker
#SBATCH --output=logs/slurm/poker-%A_%a.out

HANDS=${HANDS_PER_SHARD:-2000}
S=$SLURM_ARRAY_TASK_ID
SEED=$(( 1300 + S * HANDS ))

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate llm-vs-llm
export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONNOUSERSITE=1
cd /vision/u/jevon/cs153-project
PY=/vision/u/jevon/miniconda3/envs/llm-vs-llm/bin/python
DIR=logs/13_shards/shard_$(printf '%03d' "$S")
echo "shard $S | seed $SEED | hands $HANDS | node $SLURM_JOB_NODELIST"

$PY llm_vs_llm.py \
--agent0 hf:jevonmao/llama31-8b-gtow-lora-v2 \
--agent1 hf:YiPz/llama3-8b-pokerbench-sft \
--hf-8bit --concurrency 4 --prompt-format gtow \
--num-hands "$HANDS" --seed "$SEED" --checkpoint 50 \
--output-dir "$DIR"
