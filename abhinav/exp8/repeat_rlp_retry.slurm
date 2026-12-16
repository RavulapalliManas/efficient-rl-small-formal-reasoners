#!/usr/bin/env bash
#SBATCH --job-name=lean-q35-repeat
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=02:00:00
#SBATCH --output=qwen35-repeat-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$PWD/../exp7:$project${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python"
"$python" -u repeat_diagnostics.py --project "$project" --output "$PWD/repeat-$SLURM_JOB_ID" --rlp-only --saved-thoughts "$PWD/repeat-2431/exp6_rlp/thoughts.json"
