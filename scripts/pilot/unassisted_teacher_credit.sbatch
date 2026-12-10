#!/bin/bash
#SBATCH --job-name=rl-open-proof-teacher-credit
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
export PYTHONPATH="$PWD/unassisted-credit-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
test "$(cat run-2406.exit)" = 0
sha256sum unassisted-credit-v1/*.py unassisted-credit-v1/protocol.json \
    student-eval-v1/collect_progress.py student-eval-v1/whole_proof_sft.py lean/verify.py
"$runtime" unassisted-credit-v1/unassisted_teacher_credit.py
"$runtime" unassisted-credit-v1/recount_generation_controls.py --unassisted-teacher-credit \
    > "run-${SLURM_JOB_ID}.unassisted-credit-recount.jsonl"
