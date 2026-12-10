#!/bin/bash
#SBATCH --job-name=rl-qwen-measured-progress
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:55:00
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
sha256sum qwen-measured-v1/student_policy_rl.py qwen-measured-v1/student_eval_recount.py qwen-measured-v1/protocol.json
audit_status=0
"$runtime" protected-panel-v1/audit_protected_split.py --eligible-cohort || audit_status=$?
printf 'protected_panel_audit\t%s\n' "$audit_status" > "run-${SLURM_JOB_ID}.preflight.tsv"
"$runtime" qwen-measured-v1/student_policy_rl.py --reward measured_progress
"$runtime" qwen-measured-v1/student_policy_rl.py --reward measured_progress --evaluate
"$runtime" qwen-measured-v1/student_eval_recount.py --baseline terminal --reward measured_progress
