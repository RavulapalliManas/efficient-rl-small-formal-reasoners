#!/bin/bash
#SBATCH --job-name=rl-fresh-dev-panel
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/expanded-sft-v1:$PWD/student-eval-v1:$PWD/lean"
code="$PWD/fresh-dev-panel-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
sha256sum "$code"/*.py "$code/protocol.json" "$code/setup_status.json" lean/verify.py
panel=0
"$runtime" "$code/freeze_fresh_dev_panel.py" || panel=$?
printf 'fresh_dev_panel\t%s\n' "$panel" > "run-${SLURM_JOB_ID}.stages.tsv"
timeouts=0
"$runtime" "$code/replay_lean_timeouts.py" || timeouts=$?
printf 'lean_timeout_replay\t%s\n' "$timeouts" >> "run-${SLURM_JOB_ID}.stages.tsv"
credit=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$PWD/cache/hf"
sha256sum curriculum-reward-v1/student_policy_rl.py curriculum-reward-v1/recount_generation_controls.py
PYTHONPATH="$PWD/curriculum-reward-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PYTHONPATH" \
    "$runtime" "$PWD/curriculum-reward-v1/recount_generation_controls.py" --unresolved-terminal-credit \
    > "run-${SLURM_JOB_ID}.terminal-credit-recount.jsonl" || credit=$?
printf 'terminal_credit_recount\t%s\n' "$credit" >> "run-${SLURM_JOB_ID}.stages.tsv"
if (( panel != 0 || timeouts != 0 || credit != 0 )); then exit 1; fi
