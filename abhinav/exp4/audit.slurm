#!/usr/bin/env bash
#SBATCH --job-name=lean-teacher-audit
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=teacher-audit-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
"$python" -u teacher_audit.py --project "$project" --output "$PWD/audit-$SLURM_JOB_ID"
