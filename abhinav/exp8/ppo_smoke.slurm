#!/usr/bin/env bash
#SBATCH --job-name=lean-q35-ppo-smoke
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
#SBATCH --output=qwen35-ppo-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$PWD/../exp7:$project${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python"
"$python" -u ppo_smoke.py --project "$project" --output "$PWD/ppo-smoke-$SLURM_JOB_ID"
