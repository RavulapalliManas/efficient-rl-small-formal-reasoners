#!/usr/bin/env bash
#SBATCH --job-name=lean-q35-full-rl
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=qwen35-full-rl-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec bash full_rl_suite.slurm "$PWD/full-rl-2443"
