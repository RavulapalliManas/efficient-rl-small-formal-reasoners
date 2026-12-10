#!/bin/bash
#SBATCH --job-name=rl-subgoal-sft-prep
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/expanded-sft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
code="$PWD/lean-subgoal-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
audit="$PWD/headroom-recount-v1/recount_generation_controls.py"
sha256sum "$code/lean_subgoal_sft.py" "$code/protocol.json" "$audit" expanded-sft-v1/whole_proof_sft.py lean/verify.py
stages="run-${SLURM_JOB_ID}.stages.tsv"
recount=0
if test -s run-2414.exit && test "$(cat run-2414.exit)" = 0; then
    "$runtime" "$audit" --expanded-headroom > "run-${SLURM_JOB_ID}.headroom-recount.jsonl" || recount=$?
    printf 'headroom_recount\t%s\n' "$recount" > "$stages"
else
    printf 'headroom_recount\tnot_available\n' > "$stages"
fi
original_targets=0
"$runtime" "$audit" --expanded-sft-plan-targets > "run-${SLURM_JOB_ID}.plan-targets-recount.jsonl" || original_targets=$?
printf 'original_plan_targets\t%s\n' "$original_targets" >> "$stages"
preparation=0
"$runtime" "$code/lean_subgoal_sft.py" || preparation=$?
printf 'subgoal_preparation\t%s\n' "$preparation" >> "$stages"
if (( preparation != 0 )); then exit "$preparation"; fi
if (( recount != 0 || original_targets != 0 )); then exit 1; fi
