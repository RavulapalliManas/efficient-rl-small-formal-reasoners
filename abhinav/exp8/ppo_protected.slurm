#!/usr/bin/env bash
#SBATCH --job-name=lean-q35-ppo-test
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=30:00:00
#SBATCH --output=qwen35-ppo-test-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$PWD/../exp7:$project${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python"
sft="$project/abhinav/exp3/run-2313/student/final"
out="$PWD/ppo-protected-$SLURM_JOB_ID"
mkdir "$out"
scratch="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-q35-test-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
"$python" -u ppo_protected.py prepare --project "$project" --experiment "$PWD" --export "$scratch" --output "$out"
common=(--qwen35 --repl-workers 3 --repo "$project/repo"
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean"
  --mathlib "$project/mathlib4" --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" --base "$sft")

for arm in ppo grpo sft; do
  model="$scratch/$arm"
  if [[ "$arm" == "sft" ]]; then model="$sft"; fi
  echo "Protected TEST primary pass for $arm"
  "$python" -u ../exp4/evaluate_protected.py "${common[@]}" --trained "$model" \
    --output "$out/$arm-primary" 2>&1 | tee "$out/$arm-primary.log"
  gzip "$out/$arm-primary/trained.jsonl"
  echo "Protected TEST context recovery for $arm"
  "$python" -u ../exp4/evaluate_protected.py "${common[@]}" --trained "$model" \
    --output "$out/$arm-context" --setup-retry "$project/protected_test_setup_contexts.json" \
    --setup-retry-from "$out/$arm-primary" \
    --setup-retry-reference-panel "$project/protected-test-2303/panel.json" 2>&1 | tee "$out/$arm-context.log"
  gzip "$out/$arm-context/trained.jsonl"
done
"$python" -u ppo_protected.py compare --project "$project" --output "$out"
