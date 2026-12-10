#!/bin/bash
#SBATCH --job-name=rl-checked-hint-context
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=29G
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/checked-hint-context-v1:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
sha256sum checked-hint-context-v1/verified_teacher_excerpt.py checked-hint-context-v1/graph_pilot.py \
    checked-hint-context-v1/recount_generation_controls.py checked-hint-context-v1/protocol.json
"$runtime" checked-hint-context-v1/verified_teacher_excerpt.py --context-comparison
"$runtime" checked-hint-context-v1/recount_generation_controls.py --checked-hint-context > "run-${SLURM_JOB_ID}.checked-hint-recount.jsonl"
