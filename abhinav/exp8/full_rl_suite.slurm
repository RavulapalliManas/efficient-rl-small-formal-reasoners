#!/usr/bin/env bash
#SBATCH --job-name=lean-q35-full-rl
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=qwen35-full-rl-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$PWD/../exp7:$project${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python"
out="${1:-$PWD/full-rl-$SLURM_JOB_ID}"
mkdir -p "$out"
base="$project/abhinav/exp3/run-2313/student/final"
scratch="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-q35-full-rl-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
for arm in terminal teacher teacher_local grpo; do
  echo "Qwen3.5 full RL arm $arm"
  resume=()
  if [[ -f "$out/$arm/inputs.json" ]]; then resume=(--resume); fi
  "$python" -u repeat_rl.py --project "$project" --arm "$arm" --output "$out/$arm" \
    --export "$scratch/$arm" "${resume[@]}"
done
"$python" -u ../exp4/evaluate_dev.py --qwen35 --recover-lean --lean-timeout 120 --repo "$project/repo" \
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean" \
  --mathlib "$project/mathlib4" --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" \
  --base "$scratch/terminal" --trained "$scratch/teacher" --sft "$base" \
  --extra-model "teacher_local=$scratch/teacher_local" --extra-model "grpo=$scratch/grpo" \
  --output "$out/dev-$SLURM_JOB_ID" --repl-workers 3
cmp "$out/dev-$SLURM_JOB_ID/panel.json" "$project/dev-comparison/panel.json"
