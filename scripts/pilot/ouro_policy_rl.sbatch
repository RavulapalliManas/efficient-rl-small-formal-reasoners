#!/bin/bash
#SBATCH --job-name=rl-ouro-terminal
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
export PYTHONPATH="$PWD/cache/ouro-python-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
test -s ouro-sft-20261203-a/sft-summary.json
sha256sum ouro-policy-v1/student_policy_rl.py ouro-policy-v1/ouro_dev.py ouro-policy-v1/protocol.json \
    ouro-policy-v1/student_eval_recount.py \
    student-eval-v1/collect_progress.py student-eval-v1/grader_pilot.py \
    student-eval-v1/reward_viability.py student-eval-v1/whole_proof_sft.py
"$runtime" ouro-policy-v1/student_policy_rl.py --model ouro --reward terminal
"$runtime" ouro-policy-v1/student_policy_rl.py --model ouro --reward sft --evaluate
"$runtime" ouro-policy-v1/student_policy_rl.py --model ouro --reward terminal --evaluate
"$runtime" ouro-policy-v1/student_eval_recount.py --model ouro --baseline sft --reward terminal
