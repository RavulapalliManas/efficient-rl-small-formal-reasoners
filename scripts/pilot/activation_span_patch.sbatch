#!/bin/bash
#SBATCH --job-name=rl-qwen-activation-span
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:35:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/activation-span-v1:$PWD/patch-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
test "$(cat run-2383.exit)" = 0
sha256sum activation-span-v1/*.py activation-span-v1/protocol.json patch-v1/grader_pilot.py lean/verify.py
"$runtime" activation-span-v1/activation_patch.py --archived-span
"$runtime" activation-span-v1/recount_generation_controls.py --activation-span > "run-${SLURM_JOB_ID}.activation-span-recount.jsonl"
