#!/bin/bash
#SBATCH --job-name=rl-overfit-check-qwen
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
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
environment="$code:$controls:$screen:$PWD/curriculum-reward-v4:$PWD/expanded-sft-v1:$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
sha256sum "$code/overfit_check.py" "$code/protocol.json" "$controls/frozen_student_controls.py" "$screen/fresh_train_screen.py" curriculum-reward-v4/student_policy_rl.py expanded-sft-v1/grader_pilot.py expanded-sft-v1/whole_proof_sft.py lean/verify.py sft-expanded-20261203-a/sft-train.jsonl train-screen-controls-20261209-a/cases.json train-screen-controls-20261209-a/qwen/in_sample_greedy/attempts.jsonl
# Known-answer test of the path from an SFT policy to a Lean verdict, on 36 SFT theorems. This job is the one writer
# of train-overfit-check-20261209-a/qwen. The first stage needs the tokenizer and Lean only. The stages that read the
# screen adapter come next: its replay, and the decode pass over its 36 saved greedy attempts. Then the fit and the
# stages of the fitted adapter.
# Peak GPU memory: the fit as the Qwen SFT run, 7.99 GB in job 2403 (sft-summary.json). The decode pass holds one
# attempt of at most 8,548 tokens: the logits of 2048 positions (1.0 GB) and, at most, one attention matrix for each
# head of a layer (8,548 x 8,548 x 2 bytes = 146 MB for each head).
# Time: the decode pass makes 93 forward passes. 100 passes of the fit hold 2,277,800 tokens, about 45 min at the
# 851 tokens/s of job 2403. Each of the 72 attempts takes at most 166 s, the longest attempt of the saved greedy arm
# of job 2506: 3.3 h in all.
PYTHONPATH="$environment" "$runtime" "$code/overfit_check.py" references qwen
printf 'qwen_references\t0\n' >> "run-${SLURM_JOB_ID}.stages.tsv"
for stage in "replay screen" "decode screen greedy" "fit" "replay fitted" "sample fitted greedy" "sample fitted sampled"; do
  "$runtime" -c 'import sys, torch
free, total = torch.cuda.mem_get_info()
print(f"gpu_slice before_stage={sys.argv[1]!r} total_gib={total / 2**30:.2f} free_gib={free / 2**30:.2f}", flush=True)
sys.exit(0 if free >= 8 * 2**30 else 3)' "$stage" || { echo "The GPU slice has less than 8 GiB free before the stage: $stage" >&2; exit 3; }
  read -r command arguments <<< "$stage"
  # shellcheck disable=SC2086
  PYTHONPATH="$environment" "$runtime" "$code/overfit_check.py" "$command" qwen $arguments
  printf 'qwen_%s\t0\n' "${stage// /_}" >> "run-${SLURM_JOB_ID}.stages.tsv"
done
