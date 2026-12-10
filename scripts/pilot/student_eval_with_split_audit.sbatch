#!/bin/bash
#SBATCH --job-name=rl-student-paired-eval
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
if ! "$HOME/projects/mlsys/.venv/bin/python" split-audit-v1/audit_protected_split.py; then
    printf '%s\n' 'Protected split audit failed. Continuing independently on the frozen TRAIN and DEV panels.' >&2
fi
exec bash student-eval-pair-a.sbatch
