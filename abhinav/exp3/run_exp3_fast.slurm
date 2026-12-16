#!/usr/bin/env bash
#SBATCH --job-name=lean-qwen35-exp3-fast
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=exp3-fast-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export EXP3_USE_FAST=1 EXP3_USE_NODE_STORAGE=1
exec bash run_exp3.slurm
