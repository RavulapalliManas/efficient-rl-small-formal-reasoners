#!/bin/bash
#SBATCH --job-name=rl-engine-checks
#SBATCH --partition=gpu-medium
#SBATCH --account=phd
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

# EXP-034 follow-up: Lean REPL tactic mode, then vLLM serving the unmerged LoRA adapter. No model update.
# Second job: adapter swap only. This job is the one writer of engine-checks-20261210-b.
set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
stage() { printf '%s\t%s\n' "$1" "$2" >> "run-${SLURM_JOB_ID}.stages.tsv"; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0  # See fast_grpo_smoke.sbatch.
env_dir="$PWD/cache/vllm-env-v1"
python="$env_dir/bin/python"
code="$PWD/fast-grpo-v1"
out="$PWD/engine-checks-20261210-b"
export PATH="$env_dir/bin:$PATH"
nvcc_dir=$(ls -d "$env_dir"/lib/python3.12/site-packages/nvidia/cu*/bin | head -1)
export CUDA_HOME="$(dirname "$nvcc_dir")" PATH="$nvcc_dir:$PATH"
export LIBRARY_PATH="$PWD/cache/cuda-link-v1${LIBRARY_PATH:+:$LIBRARY_PATH}"
export FLASHINFER_JIT_DIR="$PWD/cache/flashinfer-jit-v1" FLASHINFER_WORKSPACE_BASE="$PWD/cache/flashinfer-jit-v1"
export QWEN_SNAPSHOT=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
sha256sum "$code/engine_checks.py" "$code/fast_rollout.py" "$code/protocol.json" "$code/verify.py"
status=0
PYTHONPATH="$code" "$python" "$code/engine_checks.py" swap --out "$out" --rows 16 || status=$?
stage swap "$status"
