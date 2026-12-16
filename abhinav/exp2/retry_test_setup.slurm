#!/usr/bin/env bash
#SBATCH --job-name=lean-test-setup-retry
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
#SBATCH --output=protected-test-setup-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
export PATH="$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin:$PATH"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python="$HOME/.venvs/lean-prover-b200/bin/python"
if [[ $# -ne 0 && $# -ne 2 ]]; then
  echo "Usage: bash retry_test_setup.slurm [original_test_output context_plan.json]" >&2
  exit 2
fi
original="${1:-$PWD/protected-test-2303}"
plan="${2:-$PWD/protected_test_setup_contexts.json}"
exec "$python" -u evaluate_test.py --repl-workers 3 --repo "$PWD/repo" \
  --lean "$(command -v lean)" --mathlib "$PWD/mathlib4" \
  --repl "$PWD/repl-v4.10.0-rc1/.lake/build/bin/repl" --base "$PWD/student-qwen05b-7ae5576" \
  --trained "$PWD/full-train/student/final" --setup-retry "$plan" --setup-retry-from "$original" \
  --output "$PWD/protected-test-setup-$SLURM_JOB_ID"
