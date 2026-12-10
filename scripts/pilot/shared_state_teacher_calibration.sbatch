#!/bin/bash
#SBATCH --job-name=rl-shared-state-teacher
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=03:30:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
code="$PWD/shared-state-teacher-v1"
environment="$code:$PWD/curriculum-reward-v4:$PWD/expanded-sft-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
test "$(cat run-2425.exit)" = 0
test -s run-2425.curriculum-recount.jsonl
sha256sum "$code"/*.py "$code/protocol.json" curriculum-reward-v4/student_policy_rl.py lean/verify.py
failure_replay=0
PYTHONPATH="$environment" "$runtime" "$code/recount_curriculum_failures.py" \
    > "run-${SLURM_JOB_ID}.curriculum-failures.jsonl" || failure_replay=$?
printf 'failure_replay\t%s\n' "$failure_replay" > "run-${SLURM_JOB_ID}.stages.tsv"
PYTHONPATH="$environment" "$runtime" "$code/shared_state_teacher_calibration.py" qwen
printf 'qwen_branches\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
PYTHONPATH="$PWD/cache/ouro-python-v1:$environment" "$runtime" "$code/shared_state_teacher_calibration.py" ouro
printf 'ouro_branches\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
PYTHONPATH="$environment" "$runtime" "$code/shared_state_teacher_calibration.py" teacher
printf 'teacher_branches\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
"$runtime" "$code/recount_generation_controls.py" --shared-state-teacher > "run-${SLURM_JOB_ID}.shared-state-recount.jsonl"
