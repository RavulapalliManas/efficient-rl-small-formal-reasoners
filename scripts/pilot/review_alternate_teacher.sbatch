#!/bin/bash
#SBATCH --job-name=rl-alt-teacher
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/teacher-grammar-v2:$PWD/cache/python-v2:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"

original="$PWD/dev-20261203-sft-graph-a"
run="$PWD/dev-20261203-sft-graph-qwen-a"
mkdir "$run"
ln -s "$original/captures.jsonl" "$run/captures.jsonl"
cp "$original/actor-binding.json" "$run/"
"$runtime" - "$original" "$run" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

original, run = [Path(argument) for argument in sys.argv[1:]]
receipt = json.loads(Path("qwen-teacher-weight-receipt.json").read_text())
if receipt["model"] != "Qwen/Qwen3.5-4B":
    raise ValueError("Unexpected alternate teacher in the weight receipt")
config = json.loads((original / "protocol.json").read_text())
config["graph_pilot"]["teacher_model"] = receipt["model"]
revisions = json.loads((original / "model-revisions.json").read_text())
revisions[receipt["model"]] = receipt["revision"]
with (original / "captures.jsonl").open("rb") as data:
    capture_hash = hashlib.file_digest(data, "sha256").hexdigest()
config["graph_pilot"]["source_capture_sha256"] = capture_hash
for name, data in (("protocol.json", config), ("model-revisions.json", revisions)):
    with (run / name).open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
PY
sha256sum graph-v5/graph_pilot.py graph-v5/grader_pilot.py "$run/protocol.json"
"$runtime" graph-v5/graph_pilot.py review --root "$PWD" --run "$run"
"$runtime" graph-v5/graph_pilot.py recount --root "$PWD" --run "$run"
