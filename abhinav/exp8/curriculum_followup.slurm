#!/usr/bin/env bash
#SBATCH --job-name=lean-ppo-curriculum
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=16:00:00
#SBATCH --output=qwen35-ppo-curriculum-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$PWD/../exp7:$project${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python"
out="$PWD/curriculum-followup"
mkdir -p "$out"
scratch="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-curriculum-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT

"$python" - "$out" <<'PY'
import os
from pathlib import Path
import sys
import tempfile

out = Path(sys.argv[1])
mib = 1024**2
pending = []
headroom = 24 * mib
for name in ("sft_then_ppo", "ppo_only"):
    arm = out / name
    if (arm / "training_complete.json").is_file():
        continue
    commits = sorted(arm.glob("round-*/commit.pt"))
    point = int(commits[-1].parent.name.removeprefix("round-")) if commits else 0
    headroom += 19 * mib * sum(n > point for n in (4, 8))
    if name == "sft_then_ppo" and not (arm / "sft-start.safetensors").exists():
        headroom += 37 * mib
    pending.append((point, bool(commits)))
peak = headroom
for i, (point, has_commit) in enumerate(pending):
    # Hold the previous live commit until the new one is durable. Each finished
    # arm retains policy and critic weights without its Adam moments.
    commit_peak = 218 * mib if not has_commit else 109 * mib
    if point == 8:
        commit_peak = 0
    export_peak = 37 * mib + (109 * mib if not has_commit else 0)
    peak = max(peak, headroom + i * 37 * mib + max(commit_peak, export_peak))
with tempfile.TemporaryFile(dir=out) as probe:
    os.posix_fallocate(probe.fileno(), 0, peak)
print(f"Verified {peak / mib:.1f} MiB checkpoint headroom.", flush=True)
PY

for arm in sft_then_ppo ppo_only; do
  resume=()
  if [[ -f "$out/$arm/inputs.json" ]]; then resume=(--resume); fi
  echo "Curriculum arm $arm"
  "$python" -u ppo_curriculum.py train --project "$project" --output "$out/$arm" --export "$scratch/$arm" \
    --curriculum-arm "$arm" "${resume[@]}"
done

"$python" - "$project" "$PWD" "$scratch/parent" <<'PY'
from pathlib import Path
import sys
import json
from safetensors.torch import load_file
import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from teacher_audit import digest

project, experiment, output = map(Path, sys.argv[1:])
base = project / "abhinav/exp3/run-2313/student/final"
parent = experiment / "ppo-full"
projection = parent / "round-08/projections.safetensors"
assert digest(projection) == json.loads((parent / "training_complete.json").read_text())["projection_sha256"]
model = AutoModelForMultimodalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
model.load_state_dict(load_file(projection), strict=False)
model.save_pretrained(output)
AutoTokenizer.from_pretrained(base, local_files_only=True).save_pretrained(output)
PY

dev="$out/dev-$SLURM_JOB_ID"
"$python" -u ../exp4/evaluate_dev.py --qwen35 --recover-lean --lean-timeout 120 --repo "$project/repo" \
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean" \
  --mathlib "$project/mathlib4" --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" \
  --base "$scratch/parent" --trained "$scratch/sft_then_ppo" --extra-model "ppo_only=$scratch/ppo_only" \
  --output "$dev" --repl-workers 3
cmp "$dev/panel.json" "$project/dev-comparison/panel.json"
"$python" - "$dev" <<'PY'
import json
from pathlib import Path
import sys

dev = Path(sys.argv[1])
report = json.loads((dev / "summary.json").read_text())
result = {}
for name, key in (("starting_ppo", "base"), ("sft_then_ppo", "trained"), ("ppo_only", "ppo_only")):
    score = report["scores"][key]
    if score["eligible"] != 96 or report["panel_size"] != 96:
        raise RuntimeError("Expected complete coverage of the 96-problem DEV panel")
    result[name] = {key: score[key] for key in ("eligible", "pass_at_1", "pass_at_4")}
    result[name].update(solved_at_1=len(score["solved_at_1"]), solved_at_4=len(score["solved_at_4"]))
print(json.dumps(result), flush=True)
(dev / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
PY
