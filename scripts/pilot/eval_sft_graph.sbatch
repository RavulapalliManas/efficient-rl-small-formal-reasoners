#!/bin/bash
#SBATCH --job-name=rl-grader-dev
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:45:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2${PYTHONPATH:+:$PYTHONPATH}"
runtime="$HOME/projects/mlsys/.venv/bin/python"

sft="$PWD/sft-20261203-a"
run="$PWD/sft-paired-20261203-b"
mkdir "$run"
cp "$sft/protocol.json" "$sft/model-revisions.json" "$sft/sft-summary.json" "$run/"
ln -s "$sft/adapter" "$run/adapter"
sha256sum graph-v2/whole_proof_sft.py graph-v2/grader_pilot.py "$run/adapter/adapter_model.safetensors"
"$runtime" graph-v2/whole_proof_sft.py eval-base --root "$PWD" --run "$run"
"$runtime" graph-v2/whole_proof_sft.py eval-sft --root "$PWD" --run "$run"
"$runtime" graph-v2/whole_proof_sft.py recount-evaluation --root "$PWD" --run "$run"
