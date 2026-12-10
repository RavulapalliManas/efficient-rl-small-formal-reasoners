#!/bin/bash
#SBATCH --job-name=rl-screen-controls-qwen
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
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
sha256sum "$code/frozen_student_controls.py" "$code/protocol.json" "$screen/fresh_train_screen.py" curriculum-reward-v4/student_policy_rl.py curriculum-reward-v4/unassisted_train_reward_check.py expanded-sft-v1/grader_pilot.py expanded-sft-v1/whole_proof_sft.py expanded-sft-v1/ouro_dev.py lean/verify.py sft-expanded-20261203-a/sft-train.jsonl
# This job is the one writer of the in-sample panel. A second run of prepare stops, because the screen file of the panel exists.
PYTHONPATH="$environment" "$runtime" "$code/frozen_student_controls.py" prepare
printf 'in_sample_panel\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
# Qwen SFT peaked at 7.99 GB of GPU memory in job 2403 (sft-summary.json), and inference uses less.
# Arm order: the shortest arm first, then the fresh panel with separate seeds, then the arm that defines the fit share,
# then the greedy arm on the fresh panel. 972 attempts. Job 2501 needed 3 h 19 min for 432 sampled attempts.
for arm in in_sample_greedy fresh_sampled_separate in_sample_sampled fresh_greedy; do
  "$runtime" -c 'import sys, torch
free, total = torch.cuda.mem_get_info()
print(f"gpu_slice before_arm={sys.argv[1]} total_gib={total / 2**30:.2f} free_gib={free / 2**30:.2f}", flush=True)
sys.exit(0 if free >= 8 * 2**30 else 3)' "$arm" || { echo "The GPU slice has less than 8 GiB free before the $arm arm" >&2; exit 3; }
  PYTHONPATH="$environment" "$runtime" "$code/frozen_student_controls.py" sample qwen "$arm"
  printf 'qwen_%s\t0\n' "$arm" >> "run-${SLURM_JOB_ID}.stages.tsv"
done
