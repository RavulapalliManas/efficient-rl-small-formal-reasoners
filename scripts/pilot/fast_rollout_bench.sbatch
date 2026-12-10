#!/bin/bash
#SBATCH --job-name=rl-fast-rollout-bench
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

# EXP-034: vLLM sampling and a Lean REPL pool against two saved Qwen control arms. No model update, no DEV or TEST row.
# This job is the one writer of cache/merged-qwen-sft-expanded-20261203-a and of fast-rollout-bench-20261210-a.
set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
stage() { printf '%s\t%s\n' "$1" "$2" >> "run-${SLURM_JOB_ID}.stages.tsv"; }
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME="$PWD/cache/hf" PIP_CACHE_DIR="$PWD/cache/pip"
env_dir="$PWD/cache/vllm-env-v1"
python="$env_dir/bin/python"
code="$PWD/fast-rollout-v1"
# The kernel build settings that setup jobs 2546 to 2549 needed (vllm_setup.sbatch).
export PATH="$env_dir/bin:$PATH"
nvcc_dir=$(ls -d "$env_dir"/lib/python3.12/site-packages/nvidia/cu*/bin | head -1)
export CUDA_HOME="$(dirname "$nvcc_dir")" PATH="$nvcc_dir:$PATH"
export LIBRARY_PATH="$PWD/cache/cuda-link-v1${LIBRARY_PATH:+:$LIBRARY_PATH}"
export FLASHINFER_JIT_DIR="$PWD/cache/flashinfer-jit-v1" FLASHINFER_WORKSPACE_BASE="$PWD/cache/flashinfer-jit-v1"
# peft is in vllm-env-v1.lock.txt; jobs do not install packages.
"$python" -c 'import peft' || { echo "peft missing: environment differs from vllm-env-v1.lock.txt" >&2; exit 1; }
"$python" -m pip list 2>/dev/null | grep -i -E '^(vllm|torch|transformers|peft) '
sha256sum "$code"/*.py "$code/protocol.json" "$code/verify.py"
nproc; free -g | head -2
export QWEN_SNAPSHOT=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0  # Same plain PyTorch layers as the trainer; see fast_grpo_smoke.sbatch.
# Job 2556: the vLLM engine process outlived its stage and held 6.61 GiB of the next stage's GPU. Each stage runs in
# its own process group, and the group is stopped when the stage ends.
export PYTHONPATH="$code"
in_group() { setsid "$@" & local leader=$!; local status=0; wait "$leader" || status=$?; kill -TERM -- "-$leader" 2>/dev/null || true; sleep 5; kill -KILL -- "-$leader" 2>/dev/null || true; return "$status"; }
in_group "$python" "$code/fast_rollout.py" bench --workers 5
stage bench 0
nvidia-smi --query-gpu=memory.used --format=csv
in_group "$python" "$code/fast_rollout.py" parity
stage parity 0
