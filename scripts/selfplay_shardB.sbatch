#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --constraint=24G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --job-name="poker-B"
#SBATCH --output=poker-B-%j.out
#
# Shard B of the 20,000-hand v2-ft vs PokerBench LLM self-play experiment.
# Plays env-seeds 11300..21299 (the second 10,000 hands) into a fresh folder.
# Shard A (--seed 1300) covers 1300..11299; B (--seed 11300) picks up exactly
# where A ends — together they are the same 20,000-hand set as a single
# --seed 1300 --num-hands 20000 run, no overlap.
#
# --gres=gpu:1 -> one whole GPU (two 8-bit 8B models ~16 GB, fits 24 GB).
# Resubmit this same script if it hits the walltime limit — it auto-resumes.
#
#   sbatch scripts/selfplay_shardB.sbatch

source /vision/u/jevon/miniconda3/etc/profile.d/conda.sh
conda activate llm-vs-llm

export HF_HOME=/vision/u/jevon/.cache/huggingface
export PYTHONNOUSERSITE=1            # ignore stray ~/.local packages
unset PIP_TARGET PIP_PREFIX

cd /vision/u/jevon/cs153-project
PY=/vision/u/jevon/miniconda3/envs/llm-vs-llm/bin/python

echo "SLURM_JOBID=$SLURM_JOBID  node=$SLURM_JOB_NODELIST  gpu=$CUDA_VISIBLE_DEVICES"

$PY llm_vs_llm.py \
  --agent0 hf:jevonmao/llama31-8b-gtow-lora-v2 \
  --agent1 hf:YiPz/llama3-8b-pokerbench-sft \
  --hf-8bit --concurrency 4 --prompt-format gtow \
  --num-hands 10000 --seed 11300 --checkpoint 50 \
  --output-dir logs/13b_selfplay_8Bft_vs_pokerbench

echo "Done"
