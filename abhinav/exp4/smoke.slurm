#!/usr/bin/env bash
#SBATCH --job-name=lean-teacher-rl
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=01:30:00
#SBATCH --output=teacher-rl-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
output="$PWD/run-$SLURM_JOB_ID"
export_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-exp4-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$export_dir"' EXIT
audit="${1:-$PWD/audit-$SLURM_JOB_ID/summary.json}"
if [[ $# -eq 0 ]]; then
  "$python" -u teacher_audit.py --project "$project" --output "$(dirname "$audit")"
fi
"$python" -u rl_smoke.py --project "$project" --audit "$audit" --output "$output" --export "$export_dir"
"$python" -u "$project/evaluate_dev.py" --repo "$project/repo" \
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean" \
  --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" --mathlib "$project/mathlib4" \
  --base "$export_dir/terminal" --trained "$export_dir/teacher" --output "$output/dev" --repl-workers 3
cmp "$output/dev/panel.json" "$project/dev-comparison/panel.json"
