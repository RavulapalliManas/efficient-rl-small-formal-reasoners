#!/bin/bash
#SBATCH --job-name=rl-unassisted-train-reward
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
source_path="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"

sha256sum unassisted-train-v1/unassisted_train_reward_check.py unassisted-train-v1/protocol.json \
    unassisted-train-v1/student_policy_rl.py unassisted-train-v1/ouro_dev.py unassisted-train-v1/recount_generation_controls.py \
    student-eval-v1/grader_pilot.py student-eval-v1/whole_proof_sft.py
capacity_status=0
if [[ -s ouro-dev-sft-capacity-20261203-a/summary.json ]]; then
    "$runtime" unassisted-train-v1/recount_generation_controls.py --ouro-capacity \
        > "run-${SLURM_JOB_ID}.capacity-recount.jsonl" || capacity_status=$?
    printf 'ouro_capacity_recount\t%s\n' "$capacity_status" > "run-${SLURM_JOB_ID}.preflight.tsv"
fi
qwen_status=0
ouro_status=0
PYTHONPATH="$source_path" "$runtime" unassisted-train-v1/unassisted_train_reward_check.py qwen || qwen_status=$?
printf 'qwen\t%s\n' "$qwen_status" > "run-${SLURM_JOB_ID}.stages.tsv"
if [[ -s train-unassisted-reward-check-20261203-a/cases.json ]]; then
    PYTHONPATH="$PWD/cache/ouro-python-v1:$source_path" "$runtime" unassisted-train-v1/unassisted_train_reward_check.py ouro || ouro_status=$?
    printf 'ouro\t%s\n' "$ouro_status" >> "run-${SLURM_JOB_ID}.stages.tsv"
fi
if (( qwen_status != 0 )); then
    exit "$qwen_status"
fi
exit "$ouro_status"
