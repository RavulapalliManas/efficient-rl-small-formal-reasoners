#!/bin/bash
#SBATCH --job-name=rl-ouro-anchor-stop
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:55:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
export PYTHONPATH="$PWD/cache/ouro-python-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/ouro-policy-v1:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"

sha256sum ouro-stop-v1/ouro_anchor_stop.py ouro-stop-v1/student_policy_rl.py ouro-stop-v1/protocol.json ouro-policy-v1/ouro_dev.py
if test -s dev-20261203-witness-reasoning-a/summary.json; then
    audit_status=0
    "$runtime" witness-header-v1/witness_reasoning_edit.py --replay-exact-headers || audit_status=$?
    printf 'witness_header_replay\t%s\n' "$audit_status" > "run-${SLURM_JOB_ID}.preflight.tsv"
fi
"$runtime" ouro-stop-v1/ouro_anchor_stop.py
