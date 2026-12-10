#!/bin/bash
#SBATCH --job-name=rl-ouro-headroom
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=01:20:00
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
code="$PWD/expanded-headroom-recovery-v1"
environment="$code:$PWD/expanded-headroom-v1:$PWD/expanded-sft-v1:$PWD/unassisted-credit-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
test "$(cat run-2414.exit)" = 1
test -s train-expanded-headroom-20261203-a/qwen/summary.json
sha256sum "$code"/*.py "$code/protocol.json" expanded-sft-v1/student_policy_rl.py lean/verify.py
PYTHONPATH="$PWD/cache/ouro-python-v1:$environment" "$runtime" "$code/expanded_generation_headroom.py" ouro --wider-ouro
"$runtime" "$code/recount_generation_controls.py" --recovered-expanded-headroom > "run-${SLURM_JOB_ID}.headroom-recount.jsonl"
