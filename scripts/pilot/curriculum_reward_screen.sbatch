#!/bin/bash
#SBATCH --job-name=rl-curriculum-screen
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
code="$PWD/curriculum-reward-v4"
environment="$code:$PWD/expanded-sft-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
sha256sum "$code"/*.py "$code/protocol.json" expanded-sft-v1/student_policy_rl.py lean/verify.py
PYTHONPATH="$environment" "$runtime" "$code/unassisted_train_reward_check.py" qwen --curriculum-screen
printf 'qwen_screen\t0\n' > "run-${SLURM_JOB_ID}.stages.tsv"
PYTHONPATH="$PWD/cache/ouro-python-v1:$environment" "$runtime" "$code/unassisted_train_reward_check.py" ouro --curriculum-screen
printf 'ouro_screen\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
"$runtime" "$code/recount_generation_controls.py" --curriculum-reward-screen > "run-${SLURM_JOB_ID}.curriculum-recount.jsonl"
