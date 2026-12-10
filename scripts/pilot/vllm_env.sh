# The one job environment for vLLM jobs (EXP-034). Source it from a job script after `cd` to the workspace root.
# Each line below fixed a failed job; a script that sets these by hand can drift (job 2558 lacked USE_HUB_KERNELS).
env_dir="$PWD/cache/vllm-env-v1"
python="$env_dir/bin/python"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Job 2558: transformers 5.25 uses Hub kernels by default when vLLM installs `kernels`, and train mode then downloads.
export USE_HUB_KERNELS=0
export PATH="$env_dir/bin:$PATH"
# Job 2546: the FlashInfer JIT build needs ninja and nvcc on PATH.
nvcc_dir=$(ls -d "$env_dir"/lib/python3.12/site-packages/nvidia/cu*/bin | head -1)
export CUDA_HOME="$(dirname "$nvcc_dir")" PATH="$nvcc_dir:$PATH"
# Job 2548: the FlashInfer sampling kernel links with -lcudart.
export LIBRARY_PATH="$PWD/cache/cuda-link-v1${LIBRARY_PATH:+:$LIBRARY_PATH}"
export FLASHINFER_JIT_DIR="$PWD/cache/flashinfer-jit-v1" FLASHINFER_WORKSPACE_BASE="$PWD/cache/flashinfer-jit-v1"
export QWEN_SNAPSHOT=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)

# Run one stage in its own process group and stop the whole group when the stage ends (job 2556: a vLLM engine
# process outlived its stage and held 6.61 GiB of the slice).
in_group() { setsid "$@" & local leader=$!; local status=0; wait "$leader" || status=$?; kill -TERM -- "-$leader" 2>/dev/null || true; sleep 5; kill -KILL -- "-$leader" 2>/dev/null || true; return "$status"; }
