#!/bin/bash
#SBATCH --account=vision --partition=sc-freecpu --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=build-sft-1m-v2
#SBATCH --output=logs/slurm/build-sft-1m-v2-%j.out
#
# Generate a 1M-row action_sft.jsonl from raw postflop-solver outputs.
# CPU-only, no GPU needed — pure I/O + JSON parsing + light arithmetic.
# Multiprocessing across 32 cores; reading 5,265 SRP + 1,755×2 3BP/4BP files.
# Estimated runtime ~30-60 min depending on file-cache state.
#
# Key changes vs v1 (dataset_1m/):
#   * Matchup split 75:15:10 (was 1:1:1) — mirrors real-game frequency
#   * Street split 1:1:2 (was 1:1:1) — doubles river to fix river inaccuracy
#   * aggressive_node_boost=4.0 — oversample bet/raise spots to fix call/fold dominance
#   * min_action_freq=0.15 — drop noisy low-freq labels
#   * bet_size_class tag added to metadata
#   * --hash-mod 5 --hash-keep 0 1 2 3 — SFT uses flop-hash buckets 0-3 (80%);
#     bucket 4 is held out for DPO. Hash is on the flop string (not file index),
#     so every board texture (low/high rank, paired, suited, etc.) is proportionally
#     represented in both partitions. Never use bucket 4 in SFT jobs.
#
# After this job finishes, run rebalance_solver_sft.py locally to even out
# call/fold/check/bet counts:
#   python scripts/rebalance_solver_sft.py \
#       --input  /vision/u/jevon/postflop-solver/data/dataset_1m_v2/action_sft.jsonl \
#       --output /vision/u/jevon/postflop-solver/data/dataset_1m_v2/action_sft_balanced.jsonl
#
# Submit:
#   mkdir -p logs/slurm
#   sbatch scripts/build_solver_sft_1m.sbatch

set -euo pipefail

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate solver-sft

pip install -q orjson 2>/dev/null || true

cd /vision/u/jevon/cs153-project

mkdir -p /vision/u/jevon/postflop-solver/data/dataset_1m_v2

python scripts/build_solver_sft_1m.py \
    --solves-dir /vision/u/jevon/postflop-solver/solves \
    --out /vision/u/jevon/postflop-solver/data/dataset_1m_v2/action_sft.jsonl \
    --target-rows 1000000 \
    --matchup-weights 75:15:10 \
    --street-weights 1:1:2 \
    --aggressive-node-boost 4.0 \
    --min-action-freq 0.15 \
    --combos-per-node 6 \
    --hash-mod 5 --hash-keep 0 1 2 3 \
    --workers 32 \
    --seed 42
# NOTE: bucket 4 (--hash-keep 4) is held out for DPO. Do not add 4 here.

echo "==== generation done ===="
echo "Row count:"
wc -l /vision/u/jevon/postflop-solver/data/dataset_1m_v2/action_sft.jsonl
