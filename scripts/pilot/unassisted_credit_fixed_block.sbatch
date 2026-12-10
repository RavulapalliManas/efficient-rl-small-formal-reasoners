#!/bin/bash
#SBATCH --job-name=rl-teacher-fixed-block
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
export PYTHONPATH="$PWD/teacher-fixed-block-v1:$PWD/unassisted-credit-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
test "$(cat run-2410.exit)" = 0
test "$(cat run-2412.exit)" = 0
sha256sum teacher-fixed-block-v1/*.py teacher-fixed-block-v1/protocol.json \
    unassisted-credit-v1/unassisted_teacher_credit.py unassisted-credit-v1/grader_pilot.py lean/verify.py
"$runtime" teacher-fixed-block-v1/recount_generation_controls.py --expanded-train \
    > "run-${SLURM_JOB_ID}.expanded-cap-recount.jsonl"
"$runtime" teacher-fixed-block-v1/unassisted_credit_crossover.py --fixed-block
"$runtime" teacher-fixed-block-v1/recount_generation_controls.py --teacher-credit-fixed-block \
    > "run-${SLURM_JOB_ID}.fixed-block-recount.jsonl"
