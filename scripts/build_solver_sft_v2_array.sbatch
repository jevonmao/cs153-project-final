#!/bin/bash
#SBATCH --account=vision --partition=sc-freecpu --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=build-sft-v2
#SBATCH --output=logs/slurm/build-sft-v2-%A_%a.out
#SBATCH --array=0-2
#
# Array job: one task per matchup (SRP / 3BP / 4BP), all three run in parallel.
# Outputs: dataset_1m_v2/SRP_action_sft.jsonl, 3BP_action_sft.jsonl, 4BP_action_sft.jsonl
# After all tasks complete, merge + rebalance:
#   cat .../SRP_action_sft.jsonl .../3BP_action_sft.jsonl .../4BP_action_sft.jsonl \
#       > .../action_sft.jsonl
#   python scripts/rebalance_solver_sft.py \
#       --input  .../action_sft.jsonl \
#       --output .../action_sft_balanced.jsonl
#
# Submit:
#   mkdir -p logs/slurm
#   sbatch scripts/build_solver_sft_v2_array.sbatch

set -euo pipefail

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate solver-sft

pip install -q orjson 2>/dev/null || true

cd /vision/u/jevon/cs153-project

OUTDIR=/vision/u/jevon/postflop-solver/data/dataset_1m_v2
mkdir -p "$OUTDIR"

# Per-task matchup and row target (75:15:10 split of 1M)
MATCHUPS=(SRP   3BP    4BP)
TARGETS=(750000 150000 100000)

MATCHUP=${MATCHUPS[$SLURM_ARRAY_TASK_ID]}
TARGET=${TARGETS[$SLURM_ARRAY_TASK_ID]}
OUTFILE="$OUTDIR/${MATCHUP}_action_sft.jsonl"

echo "=== Task $SLURM_ARRAY_TASK_ID: $MATCHUP  target=$TARGET ==="

python scripts/build_solver_sft_1m.py \
    --solves-dir /vision/u/jevon/postflop-solver/solves \
    --out        "$OUTFILE" \
    --matchups   "$MATCHUP" \
    --matchup-weights 1 \
    --target-rows "$TARGET" \
    --street-weights 1:1:2 \
    --aggressive-node-boost 4.0 \
    --min-action-freq 0.15 \
    --hash-mod 5 --hash-keep 0 1 2 3 \
    --combos-per-node 6 \
    --workers 32 \
    --seed 42

echo "=== Task $SLURM_ARRAY_TASK_ID done: $(wc -l < "$OUTFILE") rows ==="
