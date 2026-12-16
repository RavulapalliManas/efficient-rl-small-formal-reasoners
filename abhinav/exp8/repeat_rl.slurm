#!/usr/bin/env bash
#SBATCH --job-name=lean-q35-repeat-rl
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=qwen35-rl-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$PWD/../exp7:$project${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python"
arm="${1:-terminal}"
out="$PWD/rl-$SLURM_JOB_ID-$arm"
scratch="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-q35-rl-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
"$python" -u repeat_rl.py --project "$project" --arm "$arm" --output "$out" --export "$scratch/model"
"$python" -u ../exp4/evaluate_dev.py --qwen35 --lean-timeout 120 --repo "$project/repo" \
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean" \
  --mathlib "$project/mathlib4" --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" \
  --base "$project/abhinav/exp3/run-2313/student/final" --trained "$scratch/model" \
  --repl-workers 3 --output "$out/dev"
cmp "$out/dev/panel.json" "$project/dev-comparison/panel.json"
