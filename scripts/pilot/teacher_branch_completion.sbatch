#!/bin/bash
#SBATCH --job-name=rl-kimina-completion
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
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/teacher-branch-v1:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"

sha256sum teacher-completion-v1/teacher_branch_progress.py teacher-completion-v1/protocol.json \
    teacher-completion-v1/recount_generation_controls.py teacher-branch-v1/grade_choices.py student-eval-v1/grader_pilot.py
"$runtime" teacher-completion-v1/teacher_branch_progress.py --completion
"$runtime" teacher-completion-v1/recount_generation_controls.py --teacher-completion > "run-${SLURM_JOB_ID}.teacher-recount.jsonl"
