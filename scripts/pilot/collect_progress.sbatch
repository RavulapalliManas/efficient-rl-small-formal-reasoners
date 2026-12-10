#!/bin/bash
#SBATCH --job-name=rl-train-progress
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=26G
#SBATCH --time=00:35:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"

test "$(cat run-2366.exit)" = 0
sha256sum progress-v2/collect_progress.py progress-v2/grader_pilot.py progress-v2/protocol.json
"$runtime" progress-v2/collect_progress.py --include-headings
