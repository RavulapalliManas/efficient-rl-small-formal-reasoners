#!/bin/bash
#SBATCH --job-name=rl-qwen-balanced
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:45:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"

test -s dev-qwen-rl-comparison-20261203-a/summary.json
sha256sum qwen-balanced-v1/student_policy_rl.py qwen-balanced-v1/student_eval_recount.py qwen-balanced-v1/protocol.json
"$runtime" qwen-balanced-v1/student_policy_rl.py --reward terminal --terminal-weighting attempt_mean
"$runtime" qwen-balanced-v1/student_policy_rl.py --reward terminal --terminal-weighting attempt_mean --evaluate
"$runtime" qwen-balanced-v1/student_eval_recount.py --baseline terminal --reward terminal_balanced
