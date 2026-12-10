#!/bin/bash
#SBATCH --job-name=rl-fresh-dev-panel
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/expanded-sft-v1:$PWD/student-eval-v1:$PWD/lean"
code="$PWD/fresh-dev-panel-v2"
sha256sum "$code/freeze_fresh_dev_panel.py" "$code/protocol.json" "$code/setup_status.json" lean/verify.py
"$HOME/projects/mlsys/.venv/bin/python" "$code/freeze_fresh_dev_panel.py"
