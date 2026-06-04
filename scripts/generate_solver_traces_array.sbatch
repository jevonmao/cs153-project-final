#!/bin/bash
#SBATCH --account=vision --partition=sc-freecpu --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --job-name=solver-traces
#SBATCH --output=logs/slurm/solver-traces-%A_%a.out
#SBATCH --array=0-19
#
# Generate GPT-5.2 reasoning traces for the full 468k balanced solver SFT dataset.
# 20 array tasks split the file round-robin by global line index (shard_id = task_id),
# so every shard gets a representative mix of matchups/streets/actions.
#
# Uses dataset_1m_v3/action_sft_balanced.jsonl: same SFT examples as v2 with the
# GTO SOLVER CONTEXT equity block stripped and the prompt rewritten to match the
# gtow format_prompt(gsr) distribution (see scripts/strip_solver_sft_equity.py).
# v2 input and v2 teacher-trace shards under .../dataset_1m_v2/traces/ are
# preserved on disk for comparison.
#
# Each task writes to its own shard file (crash-safe, resumable):
#   data/dataset_1m_v3/traces/shard_NN_of_20.jsonl
#
# After all tasks complete, merge:
#   cat /vision/u/jevon/postflop-solver/data/dataset_1m_v3/traces/shard_*_of_20.jsonl \
#       > /vision/u/jevon/postflop-solver/data/dataset_1m_v3/traces/all_traces.jsonl
#
# Submit:
#   mkdir -p logs/slurm
#   sbatch scripts/generate_solver_traces_array.sbatch

set -euo pipefail

N_SHARDS=20
SHARD_ID=$SLURM_ARRAY_TASK_ID

INPUT=/vision/u/jevon/postflop-solver/data/dataset_1m_v3/action_sft_balanced.jsonl
OUTDIR=/vision/u/jevon/postflop-solver/data/dataset_1m_v3/traces
OUTFILE="$OUTDIR/shard_$(printf '%02d' $SHARD_ID)_of_${N_SHARDS}.jsonl"

mkdir -p "$OUTDIR"

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate pokerLLM

cd /vision/u/jevon/cs153-project

echo "=== Shard $SHARD_ID / $N_SHARDS  →  $OUTFILE ==="

python eval/solver_trace_smoke.py \
    --input      "$INPUT" \
    --models     azure:gpt-5.2 \
    --shard-id   $SHARD_ID \
    --n-shards   $N_SHARDS \
    --out-file   "$OUTFILE" \
    --concurrency 5 \
    --reasoning-effort medium

echo "=== Shard $SHARD_ID done: $(wc -l < "$OUTFILE") traces ==="
