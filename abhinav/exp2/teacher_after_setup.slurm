#!/usr/bin/env bash
#SBATCH --dependency=afterok:2250
#SBATCH --job-name=qwen3-teacher-preflight
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=teacher-preflight-%j.out
#SBATCH --error=teacher-preflight-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the directory containing teacher_preflight.py}"

# Use the staged model cache and the project Python environment.
export HF_HUB_OFFLINE=1
PYTHON_BIN="${PYTHON_BIN:-$HOME/.venvs/lean-prover-b200/bin/python}"
"$PYTHON_BIN" -u teacher_preflight.py \
  --output "teacher-preflight-${SLURM_JOB_ID:-local}.jsonl"
