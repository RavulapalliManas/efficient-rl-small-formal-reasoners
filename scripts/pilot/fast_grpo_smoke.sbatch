#!/bin/bash
#SBATCH --job-name=rl-fast-grpo-smoke
#SBATCH --partition=gpu-medium
#SBATCH --account=phd
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

# EXP-034 smoke test of the fast policy-update loop on the in-sample TRAIN panel. No DEV or TEST row.
# This job is the one writer of fast-grpo-smoke-20261210-a.
set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
stage() { printf '%s\t%s\n' "$1" "$2" >> "run-${SLURM_JOB_ID}.stages.tsv"; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0  # transformers 5.25 kernelizes by default when vLLM installs `kernels`; training mode then needs a hub download.
env_dir="$PWD/cache/vllm-env-v1"
python="$env_dir/bin/python"
code="$PWD/fast-grpo-v1"  # Separate from fast-rollout-v1, which job 2557 reads.
export PATH="$env_dir/bin:$PATH"
nvcc_dir=$(ls -d "$env_dir"/lib/python3.12/site-packages/nvidia/cu*/bin | head -1)
export CUDA_HOME="$(dirname "$nvcc_dir")" PATH="$nvcc_dir:$PATH"
export LIBRARY_PATH="$PWD/cache/cuda-link-v1${LIBRARY_PATH:+:$LIBRARY_PATH}"
export FLASHINFER_JIT_DIR="$PWD/cache/flashinfer-jit-v1" FLASHINFER_WORKSPACE_BASE="$PWD/cache/flashinfer-jit-v1"
export QWEN_SNAPSHOT=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH="$code"
sha256sum "$code"/fast_grpo.py "$code"/fast_rollout.py "$code"/protocol.json
in_group() { setsid "$@" & local leader=$!; local status=0; wait "$leader" || status=$?; kill -TERM -- "-$leader" 2>/dev/null || true; sleep 5; kill -KILL -- "-$leader" 2>/dev/null || true; return "$status"; }
in_group "$python" "$code/fast_grpo.py" --entry fast_grpo_smoke --workers 3
stage smoke 0
