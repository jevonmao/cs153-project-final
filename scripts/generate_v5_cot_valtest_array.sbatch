#!/bin/bash
#SBATCH --account=vision --partition=sc-freecpu --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --job-name=v5-cot-valtest
#SBATCH --output=logs/slurm/v5-cot-valtest-%A_%a.out
#SBATCH --array=0-9
#
# Generate gpt-5.2 teacher CoT reasoning traces for the v5 gtow val + test
# splits. Task IDs 0-4 are val shards (5-way), 5-9 are test shards (5-way).
# Round-robin sharding by global line index (mirrors the train run).
#
# val = 31,185 records, test = 31,105 records  ⇒  ~6.2k records per shard.
# At ~1s per gpt-5.2 medium-effort call with concurrency 5, expect ~20-30 min
# per shard wall time, well under the 4h limit.
#
# Outputs (crash-safe, resumable):
#   researcher-api-client/src/data/training_v5_cot/traces_val/shard_NN_of_5.jsonl
#   researcher-api-client/src/data/training_v5_cot/traces_test/shard_NN_of_5.jsonl
#
# After all 10 tasks complete, merge + assemble ShareGPT CoT files:
#   for SPLIT in val test; do
#       cat researcher-api-client/src/data/training_v5_cot/traces_${SPLIT}/shard_*_of_5.jsonl \
#           > researcher-api-client/src/data/training_v5_cot/all_traces_${SPLIT}.jsonl
#       python -c "import sys; sys.path.insert(0,'eval'); \
#           from generate_reasoning_traces import _assemble_cot; from pathlib import Path; \
#           print(_assemble_cot(Path(f'researcher-api-client/src/data/training_v5_cot/all_traces_${SPLIT}.jsonl'), \
#                               Path(f'researcher-api-client/src/data/training_v5_cot/${SPLIT}.jsonl')))"
#   done
#
# Submit:
#   mkdir -p logs/slurm
#   sbatch scripts/generate_v5_cot_valtest_array.sbatch

set -euo pipefail

N_SHARDS=5
TASK_ID=$SLURM_ARRAY_TASK_ID

if [ "$TASK_ID" -lt 5 ]; then
    SPLIT=val
    SHARD_ID=$TASK_ID
else
    SPLIT=test
    SHARD_ID=$((TASK_ID - 5))
fi

INPUT=researcher-api-client/src/data/training_v5/${SPLIT}.jsonl
OUTDIR=researcher-api-client/src/data/training_v5_cot/traces_${SPLIT}
OUTFILE="$OUTDIR/shard_$(printf '%02d' $SHARD_ID)_of_${N_SHARDS}.jsonl"

mkdir -p "$OUTDIR"

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate pokerLLM

cd /vision/u/jevon/cs153-project

echo "=== ${SPLIT} shard $SHARD_ID / $N_SHARDS  →  $OUTFILE ==="

python eval/generate_reasoning_traces.py \
    --provider azure --model gpt-5.2 \
    --input    "$INPUT" \
    --shard-id $SHARD_ID \
    --n-shards $N_SHARDS \
    --out      "$OUTFILE" \
    --concurrency 5 \
    --reasoning-effort medium

echo "=== ${SPLIT} shard $SHARD_ID done: $(wc -l < "$OUTFILE") traces ==="
