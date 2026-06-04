#!/bin/bash
#SBATCH --account=vision --partition=svl --qos=normal
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --constraint=24G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --job-name="poker-A"
#SBATCH --output=poker-A-%j.out
#
# Shard A of the 20,000-hand v2-ft vs PokerBench LLM self-play experiment.
# Plays env-seeds 1300..11299 (the first 10,000 hands), reusing the existing
# logs/13_selfplay_8Bft_vs_pokerbench/ folder so it RESUMES whatever an
# earlier (killed) run already completed — nothing is replayed.
#
# --gres=gpu:1 -> SLURM gives this job one whole GPU. Two 8-bit 8B models use
# ~16 GB VRAM, which fits a 24 GB GPU. Shard B is submitted separately; the
# two jobs land on two separate GPUs.
#
# If the job hits the walltime limit before 10,000 hands, just resubmit this
# same script — llm_vs_llm.py auto-resumes from hands.jsonl.
#
#   sbatch scripts/selfplay_shardA.sbatch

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
  --num-hands 10000 --seed 1300 --checkpoint 50 \
  --output-dir logs/13_selfplay_8Bft_vs_pokerbench

echo "Done"
