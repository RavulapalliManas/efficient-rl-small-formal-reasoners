#!/bin/bash
#SBATCH --job-name=rl-controls-ouro-fence
#SBATCH --partition=gpu-medium
#SBATCH --account=phd
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
code="$PWD/frozen-student-controls-v1"
screen="$PWD/fresh-train-screen-v1"
environment="$code:$screen:$PWD/curriculum-reward-v4:$PWD/expanded-sft-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
sha256sum "$code/frozen_student_controls.py" "$code/protocol.json" "$screen/fresh_train_screen.py" curriculum-reward-v4/student_policy_rl.py curriculum-reward-v4/unassisted_train_reward_check.py expanded-sft-v1/grader_pilot.py expanded-sft-v1/whole_proof_sft.py expanded-sft-v1/ouro_dev.py lean/verify.py ouro-sft-expanded-20261203-a/sft-train.jsonl
# Each arm samples the frozen Ouro SFT student on the 72 fresh GCD groups with the fence tokens of its SFT rows.
# The first arm keeps the seeds of the screen, so each attempt pairs with a row of job 2504. The second arm gives
# each (seed, theorem) attempt its own sampling seed. 288 attempts: 8.3 h at the mean of job 2504, 21.8 h at its maximum.
# Ouro ran an attempt at both token caps on the 23 GB slice in job 2403, so 22 GiB free is the measured need.
for arm in fresh_gcd_sft_fence fresh_gcd_sft_fence_separate; do
  "$runtime" -c 'import sys, torch
free, total = torch.cuda.mem_get_info()
print(f"gpu_slice before_arm={sys.argv[1]} total_gib={total / 2**30:.2f} free_gib={free / 2**30:.2f}", flush=True)
sys.exit(0 if free >= 22 * 2**30 else 3)' "$arm" || { echo "The GPU slice has less than 22 GiB free before the $arm arm" >&2; exit 3; }
  PYTHONPATH="$PWD/cache/ouro-python-v1:$environment" "$runtime" "$code/frozen_student_controls.py" sample ouro "$arm"
  printf 'ouro_%s\t0\n' "$arm" >> "run-${SLURM_JOB_ID}.stages.tsv"
done
