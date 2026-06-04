#!/bin/bash
#SBATCH --account=default
#SBATCH --partition=sc-freecpu
#SBATCH --job-name=gtow-collect-100k
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=21-00:00:00
#SBATCH --output=logs/slurm/gtow-collect-100k-%j.out
#SBATCH --error=logs/slurm/gtow-collect-100k-%j.err
#
# Collect 100k hands of GTO Wizard training data with aggressive parallelism.
# CPU-only (the workload is pure HTTP I/O against researcher.gtowizard.com).
#
# Submit from the repo root on `sc`:
#   mkdir -p logs/slurm
#   sbatch --export=ALL,RESEARCHER_API_KEY=$RESEARCHER_API_KEY \
#          scripts/collect_data_100k.sbatch
#
# Override knobs via env, e.g.:
#   NUM_HANDS=50000 CONCURRENCY=16 OUTPUT_DIR=data/raw_50k sbatch ...
#
# Resumability: the API tracks in-progress hands, and collect_data.py finishes
# any open ones on startup, so re-submitting after a crash picks up cleanly
# as long as OUTPUT_DIR is kept (it appends).
#
# CONCURRENCY CAP: researcher.gtowizard.com hard-caps at 20 concurrent
# hands per API key (see memory note gtow-api-concurrency-cap). >20 returns
# a non-retryable 409 that crashes collect_data.py. The previous run used
# the old default CONCURRENCY=32 and died at 9,080/100,000 hands with that
# error. Keep CONCURRENCY <= 18 to leave headroom for any in-flight hands
# that briefly stall (the API counts those toward the 20-hand limit too).

set -euo pipefail

NUM_HANDS="${NUM_HANDS:-100000}"
CONCURRENCY="${CONCURRENCY:-16}"   # was 32 — must stay <=20 per API cap
INTER_HAND_DELAY="${INTER_HAND_DELAY:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-researcher-api-client/src/data/raw_100k}"

: "${RESEARCHER_API_KEY:?must be set (use --export=ALL,RESEARCHER_API_KEY=...)}"

echo "==== SLURM job $SLURM_JOB_ID on $(hostname) ===="
echo "num_hands=$NUM_HANDS concurrency=$CONCURRENCY inter_hand_delay=$INTER_HAND_DELAY"
echo "output_dir=$OUTPUT_DIR"

cd "$SLURM_SUBMIT_DIR"
ABS_OUTPUT_DIR="$(readlink -f "$OUTPUT_DIR" 2>/dev/null || echo "$PWD/$OUTPUT_DIR")"
mkdir -p "$ABS_OUTPUT_DIR"

# researcher-api-client targets Python 3.13 via uv; .venv is pre-synced.
export PATH="/afs/cs.stanford.edu/u/jevon/.local/bin:$PATH"
cd researcher-api-client

# Make sure deps are present (no-op if already synced).
uv sync --quiet

cd src
uv run --no-sync python collect_data.py \
    --key "$RESEARCHER_API_KEY" \
    --num-hands "$NUM_HANDS" \
    --num-concurrent-hands "$CONCURRENCY" \
    --inter-hand-delay "$INTER_HAND_DELAY" \
    --output-dir "$ABS_OUTPUT_DIR"

echo "==== done ===="
