#!/bin/bash
#SBATCH --job-name=rl-expanded-headroom
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=01:40:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
code="$PWD/expanded-headroom-v1"
environment="$code:$PWD/expanded-sft-v1:$PWD/unassisted-credit-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
test -s run-2413.expanded-cap-recount.jsonl
sha256sum "$code"/*.py "$code/protocol.json" unassisted-credit-v1/unassisted_teacher_credit.py \
    expanded-sft-v1/student_policy_rl.py lean/verify.py
qwen=0
PYTHONPATH="$environment" "$runtime" "$code/expanded_generation_headroom.py" qwen || qwen=$?
printf 'qwen\t%s\n' "$qwen" > "run-${SLURM_JOB_ID}.stages.tsv"
ouro=0
PYTHONPATH="$PWD/cache/ouro-python-v1:$environment" "$runtime" "$code/expanded_generation_headroom.py" ouro || ouro=$?
printf 'ouro\t%s\n' "$ouro" >> "run-${SLURM_JOB_ID}.stages.tsv"
if (( qwen != 0 || ouro != 0 )); then exit 1; fi
