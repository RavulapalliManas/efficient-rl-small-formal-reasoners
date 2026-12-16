#!/usr/bin/env bash
#SBATCH --job-name=lean-continuation
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=28G
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=continuation-audit-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
"$python" -u continuation_audit.py --project "$(realpath ../..)" --output "$PWD/continuation-$SLURM_JOB_ID"
