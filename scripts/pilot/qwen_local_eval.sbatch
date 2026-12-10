#!/bin/bash
#SBATCH --job-name=rl-qwen-local-eval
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
export PYTHONPATH="$PWD/cache/sft-peft-v1:$PWD/cache/python-v2:$PWD/student-eval-v1:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
sha256sum student-rl-v1/student_policy_rl.py student-rl-v1/protocol.json student-eval-v1/student_policy_rl.py \
    student-eval-v1/protocol.json qwen-local-eval-v1/student_eval_recount.py
test -s dev-qwen-rl-comparison-20261203-a/summary.json
"$runtime" student-rl-v1/student_policy_rl.py --reward lean_local
"$runtime" - <<'PY'
import json
from pathlib import Path

from whole_proof_sft import digest_file

local = Path("train-qwen-rl-lean_local-20261203-a")
terminal = Path("train-qwen-rl-terminal-20261203-a")
config = lambda path: json.loads((path / "run-config.json").read_text())
left, right = config(local), config(terminal)
for key in ("config", "actor", "train_ids", "holdout_ids", "anchor_manifest_sha256"):
    if left[key] != right[key]:
        raise ValueError(f"The process and terminal policy runs disagree at {key}")
receipt = json.loads((local / "summary.json").read_text())
if digest_file(local / "adapter/adapter_model.safetensors") != receipt["adapter_sha256"]:
    raise ValueError("The saved local-reward adapter differs from the update receipt")
PY
"$runtime" student-eval-v1/student_policy_rl.py --reward lean_local --evaluate
"$runtime" qwen-local-eval-v1/student_eval_recount.py --baseline terminal --reward lean_local
