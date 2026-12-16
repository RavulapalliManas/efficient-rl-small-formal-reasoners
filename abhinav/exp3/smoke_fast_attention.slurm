#!/usr/bin/env bash
#SBATCH --job-name=exp3-fast-smoke
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=exp3-fast-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
bash fast-support/setup_fast_attention.sh
model="$PWD/qwen35-base-dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
rows="$PWD/../../full-train/data/sft_train.jsonl"
"$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python" -u fast-support/verify_fast_attention.py \
  --model "$model" --rows "$rows"
