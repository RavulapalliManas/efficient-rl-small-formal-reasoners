#!/bin/bash
#SBATCH --job-name=rl-split-binder-check
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:05:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
umask 077
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONDONTWRITEBYTECODE=1
sha256sum protected-binder-audit-v1/audit_protected_split.py
"$HOME/projects/mlsys/.venv/bin/python" protected-binder-audit-v1/audit_protected_split.py --outer-binder-overlap
