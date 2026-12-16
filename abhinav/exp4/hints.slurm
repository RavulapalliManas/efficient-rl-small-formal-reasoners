#!/usr/bin/env bash
#SBATCH --job-name=lean-teacher-hints
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=teacher-hints-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
"$python" -u hint_smoke.py --project "$project" --output "$PWD/hints-$SLURM_JOB_ID"
