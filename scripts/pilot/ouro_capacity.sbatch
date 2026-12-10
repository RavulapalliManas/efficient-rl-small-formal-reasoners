#!/bin/bash
#SBATCH --job-name=rl-ouro-capacity
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=01:15:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
export PYTHONPATH="$PWD/cache/ouro-python-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/ouro-sft-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"

test -s ouro-dev-sft-20261203-a/recount.json
sha256sum ouro-capacity-v1/ouro_capacity.py ouro-capacity-v1/protocol.json ouro-sft-v1/ouro_dev.py \
    ouro-capacity-v1/recount_generation_controls.py
recount_status=0
"$runtime" ouro-capacity-v1/recount_generation_controls.py > "run-${SLURM_JOB_ID}.generation-recount.jsonl" || recount_status=$?
printf 'generation_recount\t%s\n' "$recount_status" > "run-${SLURM_JOB_ID}.preflight.tsv"
"$runtime" ouro-capacity-v1/ouro_capacity.py
