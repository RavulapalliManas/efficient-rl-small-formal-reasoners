#!/bin/bash
#SBATCH --job-name=rl-recount-sft-coverage
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONDONTWRITEBYTECODE=1
sha256sum paired-sft-recount-v1/recount_generation_controls.py
"$HOME/projects/mlsys/.venv/bin/python" paired-sft-recount-v1/recount_generation_controls.py --paired-sft-coverage
