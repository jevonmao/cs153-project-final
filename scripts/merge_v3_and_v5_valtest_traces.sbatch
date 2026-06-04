#!/bin/bash
#SBATCH --account=vision --partition=sc-freecpu --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --job-name=merge-traces
#SBATCH --output=logs/slurm/merge-traces-%j.out
#
# Auto-runs when both upstream arrays succeed.
# Submit with:
#   sbatch --dependency=afterok:15733289:15733765 \
#       scripts/merge_v3_and_v5_valtest_traces.sbatch
#
# Steps:
#   1) Concatenate solver v3 trace shards into a single all_traces.jsonl
#      under .../dataset_1m_v3/traces/.
#   2) Concatenate the v5 gtow val + test trace shards into
#      .../training_v5_cot/all_traces_{val,test}.jsonl.
#   3) Assemble ShareGPT CoT training files
#      .../training_v5_cot/{val,test}.jsonl via
#      generate_reasoning_traces._assemble_cot — matches the existing
#      train.jsonl format (reasoning followed by <action>...</action>).
#   4) Print line counts so the job log records the corpus size.

set -euo pipefail

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate pokerLLM
cd /vision/u/jevon/cs153-project

SOLVER_TRACES_DIR=/vision/u/jevon/postflop-solver/data/dataset_1m_v3/traces
GTOW_COT_DIR=/vision/u/jevon/cs153-project/researcher-api-client/src/data/training_v5_cot

echo "=== (1) merge solver v3 shards ==="
SOLVER_OUT="$SOLVER_TRACES_DIR/all_traces.jsonl"
cat "$SOLVER_TRACES_DIR"/shard_*_of_20.jsonl > "$SOLVER_OUT"
echo "wrote $SOLVER_OUT — $(wc -l < "$SOLVER_OUT") records"

for SPLIT in val test; do
    SHARD_DIR="$GTOW_COT_DIR/traces_${SPLIT}"
    ALL="$GTOW_COT_DIR/all_traces_${SPLIT}.jsonl"
    SFT_OUT="$GTOW_COT_DIR/${SPLIT}.jsonl"

    echo "=== (2.${SPLIT}) merge gtow ${SPLIT} shards ==="
    cat "$SHARD_DIR"/shard_*_of_5.jsonl > "$ALL"
    echo "wrote $ALL — $(wc -l < "$ALL") records"

    echo "=== (3.${SPLIT}) assemble ShareGPT CoT for ${SPLIT} ==="
    python -c "
import sys
sys.path.insert(0, 'eval')
from pathlib import Path
from generate_reasoning_traces import _assemble_cot
n = _assemble_cot(Path('$ALL'), Path('$SFT_OUT'))
print(f'assembled {n} CoT examples -> $SFT_OUT')
"
    echo "wrote $SFT_OUT — $(wc -l < "$SFT_OUT") records"
done

echo "=== (4) summary ==="
wc -l \
    "$SOLVER_OUT" \
    "$GTOW_COT_DIR/train.jsonl" \
    "$GTOW_COT_DIR/val.jsonl" \
    "$GTOW_COT_DIR/test.jsonl"
