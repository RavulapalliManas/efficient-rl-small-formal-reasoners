#!/bin/bash
#SBATCH --job-name=rl-recount-train-reward
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
sha256sum unassisted-train-recount-v1/recount_generation_controls.py
"$HOME/projects/mlsys/.venv/bin/python" unassisted-train-recount-v1/recount_generation_controls.py --unassisted-train
