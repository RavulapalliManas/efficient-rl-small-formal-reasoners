#!/bin/bash
#SBATCH --job-name=rl-student-paired-eval
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
test -s train-qwen-rl-terminal-20261203-a/summary.json
sha256sum student-eval-v1/student_policy_rl.py student-eval-v1/student_eval_recount.py student-eval-v1/protocol.json
"$runtime" - <<'PY'
import hashlib
import json
import math
from pathlib import Path

from safetensors.torch import load_file

source = Path("sft-20261203-a/adapter/adapter_model.safetensors")
run = Path("train-qwen-rl-terminal-20261203-a")
learned = run / "adapter/adapter_model.safetensors"
receipt = json.loads((run / "summary.json").read_text())
binding = json.loads((run / "run-config.json").read_text())["actor"]
for path, expected in ((source, binding["adapter_sha256"]), (learned, receipt["adapter_sha256"])):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"Adapter digest differs from the learning run: {path.name}")
before, after = load_file(source), load_file(learned)
if before.keys() != after.keys() or any(before[key].shape != after[key].shape for key in before):
    raise ValueError("The saved adapters use different trainable tensor shapes")
distance = math.sqrt(sum((before[key].double() - after[key].double()).square().sum().item() for key in before))
if not math.isclose(distance, receipt["trainable_parameter_delta_l2"], rel_tol=1e-5, abs_tol=1e-8):
    raise ValueError("The observed checkpoint difference differs from the recorded gradient update")
print(json.dumps({"saved_parameter_delta_l2": distance, "adapter_tensors": len(before)}), flush=True)
PY
"$runtime" student-eval-v1/student_policy_rl.py --reward sft --evaluate
"$runtime" student-eval-v1/student_policy_rl.py --reward terminal --evaluate
"$runtime" student-eval-v1/student_eval_recount.py
