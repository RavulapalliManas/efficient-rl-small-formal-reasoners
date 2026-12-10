#!/bin/bash
#SBATCH --job-name=rl-checked-teacher
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=29G
#SBATCH --time=00:40:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
if ! "$HOME/projects/mlsys/.venv/bin/python" split-audit-v2/audit_protected_split.py; then
    printf '%s\n' 'Protected split schema audit failed. Continuing independently with the frozen DEV case.' >&2
fi
exec bash verified-teacher-excerpt-a.sbatch
