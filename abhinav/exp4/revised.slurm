#!/usr/bin/env bash
#SBATCH --job-name=lean-revised-rl
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=06:00:00
#SBATCH --output=revised-rl-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
run="${1:-$PWD/revised-$SLURM_JOB_ID}"
prior="$PWD/curriculum-2397"
export_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-revised-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$export_dir"' EXIT
resume=()
if [[ $# -gt 0 ]]; then resume=(--resume); fi
"$python" -u revised_rl.py --project "$project" --output "$run" --export "$export_dir/teacher" "${resume[@]}"
"$python" -u evaluate_dev.py --repo "$project/repo" \
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean" \
  --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" --mathlib "$project/mathlib4" \
  --base "$prior/round-08/terminal.safetensors" --trained "$export_dir/teacher" \
  --sft "$project/full-train/student/final" --output "$run/dev-$SLURM_JOB_ID" \
  --repl-workers 3 --lean-timeout 120 --prior-output "$prior/dev-2397" \
  --prior-log "$PWD/teacher-curriculum-2397.log" --prior-arms controls
cmp "$run/dev-$SLURM_JOB_ID/panel.json" "$project/dev-comparison/panel.json"
"$python" revised_report.py --run "$run" --source "$prior" --dev "$run/dev-$SLURM_JOB_ID/summary.json"
