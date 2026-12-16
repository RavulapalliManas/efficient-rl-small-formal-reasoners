#!/usr/bin/env bash
#SBATCH --job-name=lean-q35-ppo-full
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=qwen35-ppo-full-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$PWD/../exp4:$PWD/../exp5:$PWD/../exp6:$PWD/../exp7:$project${PYTHONPATH:+:$PYTHONPATH}"
python="$HOME/.venvs/lean-prover-exp3-qwen35-fast/bin/python"
out="$PWD/ppo-full"
previous="$PWD/full-rl-2443/dev-2464"
base="$project/abhinav/exp3/run-2313/student/final"
grpo="$PWD/full-rl-2443/grpo/round-08/projections.safetensors"
scratch="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-ppo-full-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
resume=()
if [[ -f "$out/inputs.json" ]]; then resume=(--resume); fi
if [[ ! -f "$out/training_complete.json" ]]; then
  # Check that the account can write checkpoints on this filesystem.
  "$python" - "$out" <<'PY'
import os
from pathlib import Path
import sys
import tempfile
mib = 1024**2
commits = sorted(Path(sys.argv[1]).glob("round-*/commit.pt"))
required = 400 * mib
if commits:
    latest = commits[-1]
    remaining = 8 - int(latest.parent.name.removeprefix("round-"))
    # One old optimizer checkpoint already counts toward the quota.
    required = 24 * mib + remaining * (latest.parent / "projections.safetensors").stat().st_size
    if remaining:
        required += latest.stat().st_size
with tempfile.TemporaryFile(dir=".") as probe:
    os.posix_fallocate(probe.fileno(), 0, required)
print(f"Verified {required / mib:.1f} MiB additional checkpoint headroom.", flush=True)
PY
fi
cmp "$previous/panel.json" "$project/dev-comparison/panel.json"
"$python" -u ppo_curriculum.py controls --previous "$previous" --previous-log "$PWD/qwen35-full-rl-2464.log" \
  --output "$scratch/controls" --projection "$grpo"
"$python" -u ppo_curriculum.py train --project "$project" --output "$out" --export "$scratch/ppo" "${resume[@]}"
"$python" -u ../exp4/evaluate_dev.py --qwen35 --recover-lean --lean-timeout 120 --repo "$project/repo" \
  --lean "$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean" \
  --mathlib "$project/mathlib4" --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" \
  --base "$grpo" --trained "$scratch/ppo" --sft "$base" --output "$out/dev-$SLURM_JOB_ID" --repl-workers 3 \
  --prior-output "$scratch/controls" --prior-log "$scratch/controls/progress.log" --prior-arms controls
cmp "$out/dev-$SLURM_JOB_ID/panel.json" "$project/dev-comparison/panel.json"
"$python" - "$out/dev-$SLURM_JOB_ID/summary.json" "$previous/summary.json" <<'PY'
import json
from pathlib import Path
import sys

result_path, reference_path = map(Path, sys.argv[1:])
result = json.loads(result_path.read_text())
reference = json.loads(reference_path.read_text())
labels = {"base": "grpo", "trained": "ppo", "sft": "sft"}
scores = {labels[key]: value for key, value in result["scores"].items()}
if result["panel_size"] != 96 or any(score["eligible"] != 96 for score in scores.values()):
    raise RuntimeError("Expected all models on 96 DEV problems")
for arm in ("grpo", "sft"):
    for key in ("solved_at_1", "solved_at_4"):
        if scores[arm][key] != reference["scores"][arm][key]:
            raise RuntimeError(f"Reused scores differ for {arm}")
comparison = {"panel_size": 96, "reference": str(reference_path), "scores": {}}
for arm, score in scores.items():
    comparison["scores"][arm] = {
        "solved_at_1": len(score["solved_at_1"]), "solved_at_4": len(score["solved_at_4"]),
        "pass_at_1": score["pass_at_1"], "pass_at_4": score["pass_at_4"],
    }
    print(arm, comparison["scores"][arm], flush=True)
result_path.with_name("comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
PY
