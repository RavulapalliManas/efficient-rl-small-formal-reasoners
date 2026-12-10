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
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/python-v2${PYTHONPATH:+:$PYTHONPATH}"
runtime="$HOME/projects/mlsys/.venv/bin/python"
stage=${1:?Use capture or compare}
run=${2:?Use a stable run ID}
variant=${3:-ordinary}
if [[ ! "$run" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    exit 2
fi
if [[ "$stage" == capture ]]; then
    mkdir "$run"
    cp protocol.json model-revisions.json dev_panel.json "$run/"
    "$runtime" lean/verify.py "$PWD/cache/lean-runtime" "$PWD/$run/lean-parity" --smoke --backend repl-parity
else
    test "$stage" == compare
    test -s "$run/captures.jsonl"
    test ! -e "$run/reviews.jsonl"
    test ! -e "$run/continuations.jsonl"
fi
"$runtime" grader_pilot.py "$stage" --run "$PWD/$run" --variant "$variant"
