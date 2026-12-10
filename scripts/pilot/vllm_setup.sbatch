#!/bin/bash
#SBATCH --job-name=rl-vllm-setup
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/setup-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/setup-%j.err

# Setup only: install vLLM in its own virtual environment and check that it loads Qwen3.5-0.8B.
# This job does not measure throughput. The registered benchmark does that.
# It does not change the shared runtime or the existing cache/python-v2 target.
set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "setup-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HOME="$PWD/cache/hf" PIP_CACHE_DIR="$PWD/cache/pip"
runtime="$HOME/projects/mlsys/.venv/bin/python"
env_dir="$PWD/cache/vllm-env-v1"
df -h "$PWD" | tail -1
if [[ ! -x "$env_dir/bin/python" ]]; then
    staging="${env_dir}-${SLURM_JOB_ID}"
    "$runtime" -m venv "$staging"
    # Install the exact set that the environment check of job 2563 recorded (vllm-env-v1.lock.txt, includes ninja).
    timeout 2400 "$staging/bin/python" -m pip install --disable-pip-version-check --progress-bar off \
        -r "$PWD/fast-grpo-v2/vllm-env-v1.lock.txt"
    mv "$staging" "$env_dir"
fi
# Job 2546: the Gated DeltaNet prefill kernel is built by FlashInfer at first use, and the build needs ninja on PATH.
# The lock holds ninja; a missing ninja means the environment differs from the lock, so stop.
[[ -x "$env_dir/bin/ninja" ]] || { echo "ninja missing: environment differs from vllm-env-v1.lock.txt" >&2; exit 1; }
export PATH="$env_dir/bin:$PATH"
nvcc_dir=$(ls -d "$env_dir"/lib/python3.12/site-packages/nvidia/cu*/bin 2>/dev/null | head -1 || true)
if [[ -n "$nvcc_dir" && -x "$nvcc_dir/nvcc" ]]; then export CUDA_HOME="$(dirname "$nvcc_dir")" PATH="$nvcc_dir:$PATH"; fi
# Job 2547: the FlashInfer sampling kernel links with -lcudart, and the pip CUDA package ships only libcudart.so.13.
cudart_dir=$(dirname "$(ls "$env_dir"/lib/python3.12/site-packages/nvidia/cu*/lib*/libcudart.so.* 2>/dev/null | head -1)")
if [[ -d "$cudart_dir" && ! -e "$cudart_dir/libcudart.so" ]]; then
    ln -s "$(basename "$(ls "$cudart_dir"/libcudart.so.* | head -1)")" "$cudart_dir/libcudart.so"
fi
mkdir -p "$PWD/cache/cuda-link-v1"
for lib in "$cudart_dir"/libcudart.so*; do ln -sf "$lib" "$PWD/cache/cuda-link-v1/"; done
export LIBRARY_PATH="$PWD/cache/cuda-link-v1:$cudart_dir${LIBRARY_PATH:+:$LIBRARY_PATH}"
ls -l "$PWD/cache/cuda-link-v1"
printf 'ninja: %s\nnvcc: %s\n' "$(command -v ninja || echo missing)" "$(command -v nvcc || echo missing)"
export FLASHINFER_JIT_DIR="$PWD/cache/flashinfer-jit-v1" FLASHINFER_WORKSPACE_BASE="$PWD/cache/flashinfer-jit-v1"
"$env_dir/bin/python" -m pip list 2>/dev/null | grep -i -E '^(vllm|torch|transformers|flashinfer.*|ninja) '
du -sh "$env_dir"
snapshot=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-0.8B/snapshots/* | head -1)
printf 'Model snapshot: %s\n' "$snapshot"
# vLLM starts its engine with spawn, which re-imports the main script, so the smoke test must be a file.
smoke="$PWD/vllm-smoke-${SLURM_JOB_ID}.py"
cat > "$smoke" <<'EOF2'
import sys
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(model=sys.argv[1], dtype="bfloat16", gpu_memory_utilization=0.6, max_model_len=8192, seed=0,
              max_num_seqs=256)  # Job 2548: 1,024 sequences exceed the 919 recurrent-state blocks on a 23 GB slice.
    outputs = llm.generate(["theorem two_add_two : 2 + 2 = 4 := by"] * 4,
                           SamplingParams(temperature=1.0, max_tokens=64, seed=0))
    for item in outputs:
        print(repr(item.outputs[0].text[:120]))
    print("vllm smoke: ok")
EOF2
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$env_dir/bin/python" "$smoke" "$snapshot"
