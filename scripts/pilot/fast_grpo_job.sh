#!/bin/bash
# EXP-034: the environment check, then one fast_grpo entry. TRAIN theorems only; no DEV or TEST row.
# Called by the lane scripts fast_grpo_lane_*.sbatch, because the Slurm Guard accepts only
# "sbatch <job-script>" with no options or arguments.
# Arguments: CODE_FOLDER ENTRY [fast_grpo.py options, for example --resume --max-seconds 9900]
# The entry's run folder has one writer: this job, or the one --resume job that follows it.
set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
stage() { printf '%s\t%s\n' "$1" "$2" >> "run-${SLURM_JOB_ID}.stages.tsv"; }
code="$PWD/$1"
entry="$2"
shift 2
source "$code/vllm_env.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$code"
sha256sum "$code"/*.py "$code"/protocol.json "$code"/vllm_env.sh
check="env-checks/${SLURM_JOB_ID}"
in_group "$python" "$code/engine_checks.py" env --out "$check"
stage env 0
in_group "$python" "$code/fast_grpo.py" --entry "$entry" "$@"
stage train 0
