#!/bin/bash
#SBATCH --job-name=rl-subgoal-sft
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
code="$PWD/lean-subgoal-fit-v1"
environment="$code:$PWD/expanded-sft-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"

test -s sft-lean-subgoal-20261203-b/summary.json
sha256sum "$code"/*.py "$code/protocol.json" expanded-sft-v1/whole_proof_sft.py lean/verify.py
qwen_recount=0
"$runtime" "$code/recount_generation_controls.py" --qwen-expanded-headroom \
    > "run-${SLURM_JOB_ID}.qwen-headroom-recount.jsonl" || qwen_recount=$?
printf 'qwen_headroom_recount\t%s\n' "$qwen_recount" > "run-${SLURM_JOB_ID}.stages.tsv"
PYTHONPATH="$environment" "$runtime" "$code/fit_lean_subgoal_sft.py" qwen
printf 'qwen_fit\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
qwen_eval=0
PYTHONPATH="$environment" "$runtime" "$code/unassisted_train_reward_check.py" qwen --lean-subgoal-sft || qwen_eval=$?
printf 'qwen_eval\t%s\n' "$qwen_eval" >> "run-${SLURM_JOB_ID}.stages.tsv"
export PYTHONPATH="$PWD/cache/ouro-python-v1:$environment"
"$runtime" "$code/fit_lean_subgoal_sft.py" ouro
printf 'ouro_fit\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
"$runtime" "$code/unassisted_train_reward_check.py" ouro --lean-subgoal-sft
printf 'ouro_eval\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
if (( qwen_eval == 0 )); then
    "$runtime" "$code/recount_generation_controls.py" --lean-subgoal-sft > "run-${SLURM_JOB_ID}.subgoal-sft-recount.jsonl"
fi
exit "$qwen_eval"
