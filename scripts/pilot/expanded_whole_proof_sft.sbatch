#!/bin/bash
#SBATCH --job-name=rl-expanded-sft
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
code="$PWD/expanded-sft-v1"
environment="$code:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"

test "$(cat run-2398.exit)" = 0
sha256sum "$code"/*.py "$code/protocol.json"
PYTHONPATH="$environment" "$runtime" "$code/expanded_whole_proof_sft.py" qwen
printf 'qwen_fit\t0\n' > "run-${SLURM_JOB_ID}.stages.tsv"
qwen_eval=0
PYTHONPATH="$environment" "$runtime" "$code/unassisted_train_reward_check.py" qwen --expanded-sft || qwen_eval=$?
printf 'qwen_eval\t%s\n' "$qwen_eval" >> "run-${SLURM_JOB_ID}.stages.tsv"
export PYTHONPATH="$PWD/cache/ouro-python-v1:$environment"
"$runtime" "$code/expanded_whole_proof_sft.py" ouro
printf 'ouro_fit\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
"$runtime" "$code/unassisted_train_reward_check.py" ouro --expanded-sft
printf 'ouro_eval\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
if (( qwen_eval == 0 )); then
    "$runtime" "$code/recount_generation_controls.py" --expanded-train > "run-${SLURM_JOB_ID}.expanded-recount.jsonl"
fi
exit "$qwen_eval"
