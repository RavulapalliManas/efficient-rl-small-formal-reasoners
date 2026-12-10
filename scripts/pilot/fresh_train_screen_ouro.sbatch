#!/bin/bash
#SBATCH --job-name=rl-fresh-screen-ouro
#SBATCH --partition=gpu-medium
#SBATCH --account=phd
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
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
# Job 2502 ran out of GPU memory in its first attempt: other processes held 35.8 GiB of the 44.25 GiB slice.
# Ouro ran an attempt at both token caps on the 23 GB slice in job 2403, so 22 GiB free is the measured need.
for shard in gcd congruences divisibility; do
  "$runtime" -c 'import sys, torch
free, total = torch.cuda.mem_get_info()
print(f"gpu_slice before_shard={sys.argv[1]} total_gib={total / 2**30:.2f} free_gib={free / 2**30:.2f}", flush=True)
sys.exit(0 if free >= 22 * 2**30 else 3)' "$shard" || { echo "The GPU slice has less than 22 GiB free before the $shard shard" >&2; exit 3; }
  PYTHONPATH="$PWD/cache/ouro-python-v1:$environment" "$runtime" "$code/fresh_train_screen.py" screen ouro "$shard"
  printf 'ouro_%s\t0\n' "$shard" >> "run-${SLURM_JOB_ID}.stages.tsv"
done
