#!/usr/bin/env bash
#SBATCH --job-name=lean-q35-smoke-dev
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=02:00:00
#SBATCH --output=qwen35-smoke-dev-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$PWD/../exp7:$project${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python"
run="$PWD/smoke-2433"
base="$project/abhinav/exp3/run-2313/student/final"
scratch="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-q35-dev-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
"$python" -u - "$run" "$base" "$scratch" <<'PY'
import json
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from teacher_audit import digest

run, base, export = map(Path, sys.argv[1:])
receipt = json.loads((run/"inputs.json").read_text())
if digest(base/"model.safetensors") != receipt["weights_sha256"]:
    raise RuntimeError("Exp 3 SFT weights do not match run 2433")
tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
for arm in ("terminal", "teacher"):
    checkpoint=run/"round-03"/f"{arm}.safetensors"
    weights=load_file(checkpoint)
    model=AutoModelForMultimodalLM.from_pretrained(base, dtype=torch.bfloat16,local_files_only=True)
    if not weights or any(model.get_parameter(k).shape != a.shape for k,a in weights.items()):
        raise RuntimeError(f"Unexpected saved projections for {arm}")
    model.load_state_dict(weights, strict=False)
    model.save_pretrained(export/arm)
    tok.save_pretrained(export/arm)
    print(f"Restored {arm} from {checkpoint.name}, SHA256 {digest(checkpoint)}", flush=True)
    del model
PY
out="$run/dev-$SLURM_JOB_ID"
"$python" -u ../exp4/evaluate_dev.py --qwen35 --recover-lean --lean-timeout 120 --repo "$project/repo" \
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean" \
  --mathlib "$project/mathlib4" --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" \
  --base "$scratch/terminal" --trained "$scratch/teacher" --sft "$base" --output "$out" --repl-workers 3 \
  --prior-output "$run/dev-2434" --prior-log "$PWD/qwen35-smoke-dev-2434.log"
cmp "$out/panel.json" "$project/dev-comparison/panel.json"
