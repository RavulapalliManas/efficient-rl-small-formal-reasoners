#!/bin/bash
#SBATCH --job-name=rl-split-type-review
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:08:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
umask 077
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/protected-binder-audit-v1:$PWD/lean"
test "$(cat run-2407.exit)" = 0
sha256sum protected-type-overlap-v1/protected_type_overlap.py protected-binder-audit-v1/audit_protected_split.py lean/verify.py
runtime="$HOME/projects/mlsys/.venv/bin/python"
type_code=0
witness_code=0
"$runtime" protected-type-overlap-v1/protected_type_overlap.py || type_code=$?
printf 'type_overlap\t%s\n' "$type_code" > "run-${SLURM_JOB_ID}.stages.tsv"
if [[ -s run-2408.checked-hint-recount.jsonl ]]; then
    export PYTHONPATH="$PWD/protected-type-overlap-v1:$PWD/student-eval-v1:$PYTHONPATH"
    sha256sum protected-type-overlap-v1/recheck_hint_witness.py protected-type-overlap-v1/witness_reasoning_edit.py
    "$runtime" protected-type-overlap-v1/recheck_hint_witness.py || witness_code=$?
    printf 'checked_hint_witness\t%s\n' "$witness_code" >> "run-${SLURM_JOB_ID}.stages.tsv"
fi
if (( type_code != 0 )); then
    exit "$type_code"
fi
exit "$witness_code"
