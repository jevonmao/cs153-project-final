#!/bin/bash
#SBATCH --account=vision --partition=sc-freecpu --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --job-name=v5-cot
#SBATCH --output=logs/slurm/v5-cot-%A_%a.out
#SBATCH --array=0-19
#
# Generate gpt-5.2 teacher CoT reasoning traces for the v5 gtow train split
# (248,931 ShareGPT examples). 20 array tasks split the file round-robin by
# global line index (shard_id = task_id), so every shard gets a representative
# mix of streets/positions/actions.
#
# Each task writes its own shard file (crash-safe, resumable — rerun resumes):
#   researcher-api-client/src/data/training_v5_cot/traces/shard_NN_of_20.jsonl
#
# After all tasks complete, merge the trace shards and assemble the ShareGPT
# CoT training file:
#   cat researcher-api-client/src/data/training_v5_cot/traces/shard_*_of_20.jsonl \
#       > researcher-api-client/src/data/training_v5_cot/all_traces.jsonl
#   python -c "import sys; sys.path.insert(0,'eval'); \
#       from generate_reasoning_traces import _assemble_cot; from pathlib import Path; \
#       print(_assemble_cot(Path('researcher-api-client/src/data/training_v5_cot/all_traces.jsonl'), \
#                           Path('researcher-api-client/src/data/training_v5_cot/train.jsonl')))"
#
# Submit:
#   mkdir -p logs/slurm
#   sbatch scripts/generate_v5_cot_traces_array.sbatch

set -euo pipefail

N_SHARDS=20
SHARD_ID=$SLURM_ARRAY_TASK_ID

INPUT=researcher-api-client/src/data/training_v5/train.jsonl
OUTDIR=researcher-api-client/src/data/training_v5_cot/traces
OUTFILE="$OUTDIR/shard_$(printf '%02d' $SHARD_ID)_of_${N_SHARDS}.jsonl"

mkdir -p "$OUTDIR"

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate pokerLLM

cd /vision/u/jevon/cs153-project

echo "=== Shard $SHARD_ID / $N_SHARDS  →  $OUTFILE ==="

python eval/generate_reasoning_traces.py \
    --provider azure --model gpt-5.2 \
    --input    "$INPUT" \
    --shard-id $SHARD_ID \
    --n-shards $N_SHARDS \
    --out      "$OUTFILE" \
    --concurrency 5 \
    --reasoning-effort medium

echo "=== Shard $SHARD_ID done: $(wc -l < "$OUTFILE") traces ==="
