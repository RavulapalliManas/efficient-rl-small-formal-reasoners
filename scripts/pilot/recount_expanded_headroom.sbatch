#!/bin/bash
#SBATCH --job-name=rl-recount-headroom
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
test "$(cat run-2414.exit)" = 0
sha256sum headroom-recount-v1/recount_generation_controls.py
runtime="$HOME/projects/mlsys/.venv/bin/python"
"$runtime" headroom-recount-v1/recount_generation_controls.py --expanded-headroom
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$PWD/cache/hf" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/expanded-sft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
"$runtime" headroom-recount-v1/recount_generation_controls.py --expanded-sft-plan-targets
