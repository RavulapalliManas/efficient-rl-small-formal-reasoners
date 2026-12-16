#!/usr/bin/env bash
#SBATCH --job-name=lean-exp4-dev
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=01:15:00
#SBATCH --output=teacher-dev-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
prior_job="${1:-2379}"
prior="$PWD/run-$prior_job"
export_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-exp4-dev-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$export_dir"' EXIT
"$python" -u - "$prior" "$export_dir" <<'PY'
import json
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from teacher_audit import digest

prior, output = map(Path, sys.argv[1:])
receipt = json.loads((prior / "inputs.json").read_text())
base = Path(receipt["base"])
if digest(base / "model.safetensors") != receipt["base_weights_sha256"]:
    raise RuntimeError("Original Exp 2 checkpoint has changed")
tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
for arm in ("terminal", "teacher"):
    path = prior / f"{arm}-round-{receipt['rounds']}.safetensors"
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
    weights = load_file(path)
    names = {
        f"model.layers.{index}.self_attn.{projection}.{name}"
        for index in range(model.config.num_hidden_layers - 2, model.config.num_hidden_layers)
        for projection in ("q_proj", "v_proj")
        for name, _ in getattr(model.model.layers[index].self_attn, projection).named_parameters()
    }
    if names != weights.keys():
        raise RuntimeError(f"Unexpected checkpoint parameters in {path}")
    model.load_state_dict(weights, strict=False)
    model.save_pretrained(output / arm)
    tokenizer.save_pretrained(output / arm)
    print(f"Restored {path.name}: SHA256 {digest(path)}", flush=True)
    del model
PY
output="$prior/dev-resume-$SLURM_JOB_ID"
PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}" "$python" -u evaluate_dev.py --repo "$project/repo" \
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean" \
  --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" --mathlib "$project/mathlib4" \
  --base "$export_dir/terminal" --trained "$export_dir/teacher" --output "$output" --repl-workers 3 \
  --prior-output "$prior/dev" --prior-log "$PWD/teacher-rl-$prior_job.log" --lean-timeout 120
cmp "$output/panel.json" "$project/dev-comparison/panel.json"
