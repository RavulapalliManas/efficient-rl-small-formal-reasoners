#!/bin/bash
#SBATCH --job-name=rl-witness-dev
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/python-v2${PYTHONPATH:+:$PYTHONPATH}"
runtime="$HOME/projects/mlsys/.venv/bin/python"

run="$PWD/dev-20261203-witness-a"
mkdir "$run"
cp graph-v3/protocol.json model-revisions.json "$run/"
sha256sum graph-v3/grader_pilot.py graph-v3/graph_pilot.py "$run/protocol.json"
"$runtime" graph-v3/graph_pilot.py witness-branch --root "$PWD" --run "$run"
