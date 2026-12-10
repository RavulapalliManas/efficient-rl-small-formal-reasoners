#!/bin/bash
#SBATCH --job-name=rl-overfit-check-ouro
#SBATCH --partition=gpu-medium
#SBATCH --account=phd
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=16:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
runtime="$HOME/projects/mlsys/.venv/bin/python"
code="$PWD/overfit-check-v1"
controls="$PWD/frozen-student-controls-v1"
screen="$PWD/fresh-train-screen-v1"
environment="$PWD/cache/ouro-python-v1:$code:$controls:$screen:$PWD/curriculum-reward-v4:$PWD/expanded-sft-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
sha256sum "$code/overfit_check.py" "$code/protocol.json" "$controls/frozen_student_controls.py" "$screen/fresh_train_screen.py" curriculum-reward-v4/student_policy_rl.py expanded-sft-v1/grader_pilot.py expanded-sft-v1/whole_proof_sft.py expanded-sft-v1/ouro_dev.py lean/verify.py ouro-sft-expanded-20261203-a/sft-train.jsonl train-screen-controls-20261209-a/cases.json
# Known-answer test of the path from an SFT policy to a Lean verdict, on 36 SFT theorems. This job is the one writer
# of train-overfit-check-20261209-a/ouro. The first stage needs the tokenizer and Lean only. The stages that read the
# screen adapter come next: its replay, its 36 greedy attempts, and the decode pass over these attempts. Then the fit
# and the stages of the fitted adapter.
# Peak GPU memory: the fit as the Ouro SFT run, 10.8 GB in job 2403 (sft-summary.json). Ouro ran an attempt at both
# token caps on the 23 GB slice in job 2403, so 22 GiB free is the measured need. The decode pass holds one attempt
# and the logits of 2048 positions: 2048 x 49,152 x 4 bytes = 0.4 GB.
# Time: 100 passes of the fit hold 2,520,600 tokens, about 4.1 h at the 172 tokens/s of job 2403. An attempt with a
# short thought takes at most 273 s, the longest of the 144 attempts of the arm fresh_gcd_sft_fence of job 2507:
# 8.2 h for 108 attempts. An attempt at both token caps needs about 520 s at the 15.8 tokens/s of that arm. If many
# attempts reach both caps, the time limit stops the job in a late stage, and the earlier stages keep their rows.
PYTHONPATH="$environment" "$runtime" "$code/overfit_check.py" references ouro
printf 'ouro_references\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
for stage in "replay screen" "sample screen greedy" "decode screen greedy" "fit" "replay fitted" "sample fitted greedy" "sample fitted sampled"; do
  "$runtime" -c 'import sys, torch
free, total = torch.cuda.mem_get_info()
print(f"gpu_slice before_stage={sys.argv[1]!r} total_gib={total / 2**30:.2f} free_gib={free / 2**30:.2f}", flush=True)
sys.exit(0 if free >= 22 * 2**30 else 3)' "$stage" || { echo "The GPU slice has less than 22 GiB free before the stage: $stage" >&2; exit 3; }
  read -r command arguments <<< "$stage"
  # shellcheck disable=SC2086
  PYTHONPATH="$environment" "$runtime" "$code/overfit_check.py" "$command" ouro $arguments
  printf 'ouro_%s\t0\n' "${stage// /_}" >> "run-${SLURM_JOB_ID}.stages.tsv"
done
