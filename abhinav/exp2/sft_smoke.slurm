#!/usr/bin/env bash
#SBATCH --job-name=lean-sft-smoke
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=sft-smoke-%j.out
#SBATCH --error=sft-smoke-%j.err

set -euo pipefail
project="${SLURM_SUBMIT_DIR:?Submit from the project directory}"
cd "$project/repo"
export HF_HUB_OFFLINE=1
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
"$python" -u scripts/train/run_sft.py \
  --config "$project/sft_smoke_config.json" \
  --data "$project/train-smoke-data" \
  --model "$project/student-qwen05b-7ae5576" \
  --output "$project/sft-smoke-${SLURM_JOB_ID}"
