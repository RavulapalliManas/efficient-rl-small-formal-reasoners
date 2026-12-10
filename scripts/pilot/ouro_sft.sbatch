#!/bin/bash
#SBATCH --job-name=rl-ouro-sft
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
export PYTHONPATH="$PWD/cache/ouro-python-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
sha256sum ouro-sft-v1/ouro_sft.py ouro-sft-v1/ouro_dev.py ouro-sft-v1/whole_proof_sft.py ouro-sft-v1/protocol.json
"$runtime" ouro-sft-v1/ouro_sft.py
