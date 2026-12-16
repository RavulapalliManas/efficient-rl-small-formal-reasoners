#!/usr/bin/env bash
#SBATCH --job-name=lean-rl-256
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=08:00:00
#SBATCH --output=teacher-curriculum-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
output="${1:-$PWD/curriculum-$SLURM_JOB_ID}"
export_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-rl256-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$export_dir"' EXIT
resume=()
if [[ $# -gt 0 ]]; then resume=(--resume); fi
"$python" -u rl_curriculum.py --project "$project" --output "$output" --export "$export_dir" "${resume[@]}"
"$python" -u evaluate_dev.py --repo "$project/repo" \
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean" \
  --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" --mathlib "$project/mathlib4" \
  --base "$export_dir/terminal" --trained "$export_dir/teacher" --sft "$project/full-train/student/final" \
  --output "$output/dev-$SLURM_JOB_ID" --repl-workers 3 --lean-timeout 120
cmp "$output/dev-$SLURM_JOB_ID/panel.json" "$project/dev-comparison/panel.json"
