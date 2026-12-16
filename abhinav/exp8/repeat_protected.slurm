#!/usr/bin/env bash
#SBATCH --job-name=lean-q35-test
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=16:00:00
#SBATCH --output=qwen35-test-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$PWD/../exp7:$project${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python"
base="$project/abhinav/exp3/run-2313/student/final"
model="$base"
out="$PWD/protected-$SLURM_JOB_ID"
mkdir "$out"
scratch="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-q35-test-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
if [[ $# -gt 0 ]]; then
  checkpoint="$(realpath "$1")"
  model="$scratch/model"
  "$python" - "$base" "$checkpoint" "$model" "$out" <<'PY'
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from repeat_rl import load
from teacher_audit import digest
from repeat_diagnostics import save

base, checkpoint, export, output = map(Path,sys.argv[1:])
weights=load_file(checkpoint)
# The training loader verifies the exact projection names before export.
model, params=load(base,weights)
del model, params
exported=AutoModelForMultimodalLM.from_pretrained(base,dtype=torch.bfloat16,local_files_only=True)
exported.load_state_dict(weights,strict=False)
exported.save_pretrained(export)
AutoTokenizer.from_pretrained(base,local_files_only=True).save_pretrained(export)
save(output/"checkpoint.json",dict(base=str(base),base_sha256=digest(base/"model.safetensors"),
                                  projections=str(checkpoint),sha256=digest(checkpoint)))
PY
fi
common=(--qwen35 --repl-workers 3 --repo "$project/repo" --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean"
  --mathlib "$project/mathlib4" --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl"
  --base "$base" --trained "$model")
"$python" -u ../exp4/evaluate_protected.py "${common[@]}" --output "$out/primary" 2>&1 | tee "$out/primary.log"
"$python" -u ../exp4/evaluate_protected.py "${common[@]}" --output "$out/context" \
  --setup-retry "$project/protected_test_setup_contexts.json" --setup-retry-from "$out/primary" \
  --setup-retry-reference-panel "$project/protected-test-2303/panel.json" 2>&1 | tee "$out/context.log"
