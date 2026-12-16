#!/usr/bin/env bash
#SBATCH --job-name=lean-qwen35-exp3
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=exp3-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
# Supports submission from either the project root or abhinav/exp3.
here="$PWD"
if [[ -f "$here/abhinav/exp3/train_qwen35.py" ]]; then
  here="$here/abhinav/exp3"
fi
root="$(cd "$here/../.." && pwd -P)"
env_dir="$HOME/.venvs/lean-prover-exp3-qwen35"
if [[ "${EXP3_USE_FAST:-0}" == 1 ]]; then
  bash "$here/fast-support/setup_fast_attention.sh"
  env_dir="$HOME/.venvs/lean-prover-exp3-qwen35-fast"
fi
python="$env_dir/bin/python"
revision=dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68
model="$here/qwen35-base-$revision"
run="$here/run-$SLURM_JOB_ID"
resume_args=()
if [[ -n "${EXP3_RESUME_CHECKPOINT:-}" ]]; then
  checkpoint="$(realpath "$EXP3_RESUME_CHECKPOINT")"
  if [[ "${EXP3_USE_NODE_STORAGE:-0}" == 1 ]]; then
    mkdir "$run"
  else
    run="$(cd "$(dirname "$checkpoint")/../.." && pwd -P)"
  fi
  resume_args=(--resume "$checkpoint")
else
  mkdir "$run"
fi
export TOKENIZERS_PARALLELISM=false
if [[ "${EXP3_USE_FAST:-0}" != 1 ]]; then
  if [[ ! -x "$python" ]]; then
    python3 -m venv "$env_dir"
  fi
  "$python" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
  "$python" -m pip install 'transformers==5.3.0' 'accelerate==1.16.0'
else
  "$python" -c 'from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available; assert is_fast_path_available, "Qwen3.5 CUDA kernels were not detected"'
fi
"$python" -m pip check
"$python" -m pip freeze > "$run/requirements-resolved.txt"
if [[ -f "$model/checkpoint.sha256" ]]; then
  # Use the copy staged ahead of the GPU allocation, after verifying its official weight checksum.
  (cd "$model"
   grep -Fxq 'c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c  model.safetensors-00001-of-00001.safetensors' checkpoint.sha256
   sha256sum --check --quiet checkpoint.sha256)
else
"$python" - "$revision" "$model" <<'PY'
from huggingface_hub import snapshot_download
import sys
snapshot_download("Qwen/Qwen3.5-0.8B-Base", revision=sys.argv[1], local_dir=sys.argv[2],
                  allow_patterns=["*.json", "*.txt", "*.safetensors"])
PY
fi
export HF_HUB_OFFLINE=1
export PATH="$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin:$PATH"
student="$run/student"
if [[ "${EXP3_USE_NODE_STORAGE:-0}" == 1 ]]; then
  if [[ -n "${EXP3_RESUME_CHECKPOINT:-}" ]]; then
    student="$(cd "$(dirname "$EXP3_RESUME_CHECKPOINT")/.." && pwd -P)"
  else
    # The project home quota cannot hold rotating optimizer checkpoints.
    scratch="$(mktemp -d "/tmp/lean-exp3-$USER-$SLURM_JOB_ID.XXXXXXXX")"
    student="$scratch/student"
  fi
  printf '%s\n' "$student" > "$run/checkpoint-location.txt"
  printf 'Training checkpoints on %s at %s\n' "$(hostname)" "$student"
fi
"$python" -u "$here/train_qwen35.py" --model "$model" --data "$root/full-train/data" --output "$student" "${resume_args[@]}"
final="$student/final"
if [[ "$student" != "$run/student" ]]; then
  mkdir -p "$run/student"
  cp "$student/run.json" "$student/inputs.json" "$run/student/"
  # The evaluator runs in BF16. Export the same dtype to fit the project quota.
  if "$python" - "$final" "$run/student" <<'PYCODE'
from pathlib import Path
import shutil
import sys
import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer

source, output = map(Path, sys.argv[1:])
staged = output / "final.tmp"
staged.mkdir(exist_ok=False)
try:
    model = AutoModelForMultimodalLM.from_pretrained(source, dtype=torch.bfloat16, local_files_only=True)
    model.save_pretrained(staged)
    AutoTokenizer.from_pretrained(source, local_files_only=True).save_pretrained(staged)
    staged.rename(output / "final")
finally:
    if staged.exists():
        shutil.rmtree(staged)
PYCODE
  then
    final="$run/student/final"
  else
    echo "Could not export the final weights to project storage. DEV will use the node-local checkpoint." >&2
  fi
fi
"$python" -u "$here/evaluate_dev.py" --repo "$root/repo" --lean "$(command -v lean)" \
  --repl "$root/repl-v4.10.0-rc1/.lake/build/bin/repl" --mathlib "$root/mathlib4" \
  --base "$model" --trained "$final" --output "$run/dev" --repl-workers 3 \
  --expect-panel "$root/dev-comparison/panel.json"
