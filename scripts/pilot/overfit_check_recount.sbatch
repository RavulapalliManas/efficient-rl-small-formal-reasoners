#!/bin/bash
#SBATCH --job-name=rl-overfit-check-recount
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
code="$PWD/overfit-check-v1"
controls="$PWD/frozen-student-controls-v1"
screen="$PWD/fresh-train-screen-v1"
environment="$code:$controls:$screen:$PWD/curriculum-reward-v4:$PWD/expanded-sft-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
sha256sum "$code/overfit_check.py" "$code/protocol.json" "$controls/frozen_student_controls.py" "$screen/fresh_train_screen.py" expanded-sft-v1/grader_pilot.py expanded-sft-v1/whole_proof_sft.py
# Reads the saved rows only, and gives the counts of the stages that are complete. Peak memory: the 108 saved Qwen
# attempts of the screen adapter, 9 MB on disk.
PYTHONPATH="$environment" "$runtime" "$code/overfit_check.py" recount > "run-${SLURM_JOB_ID}.overfit-check-recount.jsonl"
