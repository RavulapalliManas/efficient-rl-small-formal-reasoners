#!/bin/bash
#SBATCH --job-name=rl-qwen-kimina-progress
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
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/qwen-teacher-progress-v1:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"

test "$(cat run-2399.exit)" = 0
test -s dev-qwen-rl-terminal_balanced-20261203-a/summary.json
sha256sum qwen-teacher-progress-v1/student_policy_rl.py qwen-teacher-progress-v1/grader_pilot.py \
    qwen-teacher-progress-v1/student_eval_recount.py qwen-teacher-progress-v1/protocol.json
"$runtime" qwen-teacher-progress-v1/student_policy_rl.py --reward teacher_progress --terminal-weighting attempt_mean
"$runtime" qwen-teacher-progress-v1/student_policy_rl.py --reward teacher_progress --terminal-weighting attempt_mean --evaluate
"$runtime" qwen-teacher-progress-v1/student_eval_recount.py --baseline terminal_balanced --reward teacher_progress
