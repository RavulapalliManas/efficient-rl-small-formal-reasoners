#!/bin/bash
#SBATCH --job-name=rl-qwen-next
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/teacher-grammar-v2:$PWD/cache/python-v2:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
prefix="run-${SLURM_JOB_ID}"
failed=0

run_stage() {
  local name=$1
  local status=0
  local started=$SECONDS
  shift
  printf '%s started\n' "$name"
  "$runtime" "$@" > "$prefix.$name.out" 2> "$prefix.$name.err" || status=$?
  printf '%s\t%s\t%s\n' "$name" "$status" "$((SECONDS - started))" >> "$prefix.stages.tsv"
  printf '%s exited %s after %s seconds\n' "$name" "$status" "$((SECONDS - started))"
  return "$status"
}

sha256sum student-rl-v1/student_policy_rl.py progress-v2/collect_progress.py \
    teacher-notes-v1/teacher_diagnosis_only.py train-expansion-v1/collect_progress.py lean-prm-v2/fit_lean_prm.py
run_stage test_split_checksum -c '
import hashlib
import json
from pathlib import Path

split = Path("../exp031/exp031_splits_v4")
manifest = json.loads((split / "manifest.json").read_text())
expected = manifest["sha256"]["test_pool.jsonl"]
with (split / "test_pool.jsonl").open("rb") as file:
    actual = hashlib.file_digest(file, "sha256").hexdigest()
if actual != expected:
    raise ValueError("Protected test pool differs from the frozen release")
print(json.dumps({"test_pool_sha256": actual, "declared_groups": manifest["counts"]["test_pool_problems"]}))
' || failed=1
run_stage terminal_policy student-rl-v1/student_policy_rl.py --reward terminal || failed=1
run_stage proof_headings progress-v2/collect_progress.py --include-headings || failed=1
run_stage teacher_diagnosis teacher-notes-v1/teacher_diagnosis_only.py || failed=1
if run_stage expanded_anchors train-expansion-v1/reward_viability.py --expanded; then
  if run_stage expanded_progress train-expansion-v1/collect_progress.py --include-headings --expanded; then
    if [[ -s train-progress-20261203-c/measurements.jsonl ]]; then
      run_stage expanded_value_head lean-prm-v2/fit_lean_prm.py --expanded || failed=1
    else
      printf 'expanded_value_head\tskipped_no_measurements\t0\n' >> "$prefix.stages.tsv"
    fi
  else
    failed=1
  fi
else
  failed=1
fi
exit "$failed"
