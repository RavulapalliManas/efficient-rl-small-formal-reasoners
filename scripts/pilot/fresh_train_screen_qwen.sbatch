#!/bin/bash
#SBATCH --job-name=rl-fresh-screen-qwen
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=16:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
code="$PWD/fresh-train-screen-v1"
environment="$code:$PWD/curriculum-reward-v4:$PWD/expanded-sft-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
sha256sum "$code/fresh_train_screen.py" "$code/protocol.json" curriculum-reward-v4/student_policy_rl.py curriculum-reward-v4/unassisted_train_reward_check.py expanded-sft-v1/grader_pilot.py expanded-sft-v1/whole_proof_sft.py expanded-sft-v1/ouro_dev.py lean/verify.py
for shard in gcd congruences divisibility; do
  PYTHONPATH="$environment" "$runtime" "$code/fresh_train_screen.py" screen qwen "$shard"
  printf 'qwen_%s\t0\n' "$shard" >> "run-${SLURM_JOB_ID}.stages.tsv"
done
