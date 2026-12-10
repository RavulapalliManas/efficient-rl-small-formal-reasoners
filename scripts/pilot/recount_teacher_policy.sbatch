#!/bin/bash
#SBATCH --job-name=rl-recount-kimina-credit
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/lean"
sha256sum teacher-policy-recount-v1/recount_generation_controls.py lean/verify.py
"$HOME/projects/mlsys/.venv/bin/python" teacher-policy-recount-v1/recount_generation_controls.py --teacher-policy
