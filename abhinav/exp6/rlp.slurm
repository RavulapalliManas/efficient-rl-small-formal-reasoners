#!/usr/bin/env bash
#SBATCH --job-name=lean-rlp-pilot
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --output=rlp-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../exp4:$PWD/../exp5:$project${PYTHONPATH:+:$PYTHONPATH}"
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
"$python" -u rlp_pilot.py --project "$project" --output "$PWD/rlp-$SLURM_JOB_ID"
