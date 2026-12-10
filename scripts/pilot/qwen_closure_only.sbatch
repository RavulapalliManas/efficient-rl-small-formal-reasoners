#!/bin/bash
#SBATCH --job-name=rl-qwen-closure-mask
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
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/qwen-capacity-v1:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"

test -s dev-qwen-capacity-20261203-a/eval-summary.json
sha256sum qwen-closure-v1/qwen_capacity.py qwen-closure-v1/whole_proof_sft.py qwen-closure-v1/protocol.json \
    qwen-capacity-v1/student_policy_rl.py student-eval-v1/grader_pilot.py
"$runtime" qwen-closure-v1/qwen_capacity.py --closure-only
