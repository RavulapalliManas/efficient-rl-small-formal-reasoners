#!/usr/bin/env bash
#SBATCH --job-name=lean-protected-test
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=protected-test-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
exec bash protected_test.slurm 2283
