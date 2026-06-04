#!/bin/bash
#SBATCH --account=default
#SBATCH --partition=sc-freecpu
#SBATCH --job-name=gtow-cot-traces
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/gtow-cot-traces-%j.out
#SBATCH --error=logs/slurm/gtow-cot-traces-%j.err
#
# Teacher CoT reasoning-trace generation against DeepSeek-V4-Pro (Azure).
# CPU-only — the workload is pure HTTP I/O; concurrency overlaps API latency.
#
# Rate limits (Azure deployment): 500 RPM / 1M TPM. At ~790 tokens/request,
# TPM allows ~1266 req/min so RPM (500/min = 8.3 req/s) is the sole ceiling.
# Under load the deployment serves ~7.4s/request, so concurrency ~64 pushes
# throughput toward that 8.3 req/s wall (8.3 * 7.4 ≈ 62 in-flight); excess is
# self-throttled by RPM 429 backoff (TPM has ample headroom now).
#
# Submit from the repo root on `sc`:
#   sbatch scripts/generate_reasoning_traces.sbatch
#
# Resumability: generate_reasoning_traces.py appends per-line and skips
# already-done ex_idx, so re-submitting after a crash/timeout continues
# cleanly as long as the --out files are kept.

set -euo pipefail

CONCURRENCY="${CONCURRENCY:-64}"
MODEL="${MODEL:-DeepSeek-V4-Pro}"
PROVIDER="${PROVIDER:-azure}"

PY=/vision/u/jevon/miniconda3/envs/llm-vs-llm/bin/python
DATA=researcher-api-client/src/data
RESULTS=eval/results

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs/slurm "$RESULTS"

echo "==== SLURM job $SLURM_JOB_ID on $(hostname) ===="
echo "provider=$PROVIDER model=$MODEL concurrency=$CONCURRENCY"
"$PY" -c "import openai; print('openai', openai.__version__)"

# 1) TRAIN split → traces + assembled CoT ShareGPT file.
echo "---- train split ----"
"$PY" eval/generate_reasoning_traces.py \
    --provider "$PROVIDER" --model "$MODEL" \
    --input  "$DATA/training_v4/train.jsonl" \
    --out    "$RESULTS/reasoning_traces_v4_train.jsonl" \
    --cot-out "$DATA/training_v4_cot/train.jsonl" \
    --concurrency "$CONCURRENCY"

# 2) VAL split → traces + CoT (for eval_loss during student training).
echo "---- val split ----"
"$PY" eval/generate_reasoning_traces.py \
    --provider "$PROVIDER" --model "$MODEL" \
    --input  "$DATA/training_v4/val.jsonl" \
    --out    "$RESULTS/reasoning_traces_v4_val.jsonl" \
    --cot-out "$DATA/training_v4_cot/val.jsonl" \
    --concurrency "$CONCURRENCY"

echo "==== done ===="
