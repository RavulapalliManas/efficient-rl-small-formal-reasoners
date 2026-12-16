#!/usr/bin/env bash
#SBATCH --job-name=lean-hint-control
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --time=01:45:00
#SBATCH --output=matched-hints-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$project${PYTHONPATH:+:$PYTHONPATH}"
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
"$python" -u matched_hints.py --project "$project" --output "$PWD/hints-$SLURM_JOB_ID"
