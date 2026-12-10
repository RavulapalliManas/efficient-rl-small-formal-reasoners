#!/bin/bash
#SBATCH --job-name=rl-teacher-setup
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH="$PWD/cache/python-v2"
runtime="$HOME/projects/mlsys/.venv/bin/python"

"$runtime" - <<'PY'
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

model = "Qwen/Qwen3.5-4B"
release = "851bf6e"
info = HfApi().model_info(model, revision=release, files_metadata=True, token=False)
if not info.sha.startswith(release):
    raise ValueError("The model hub did not resolve the reviewed Qwen release")
expected = {file.rfilename: file.lfs.sha256 for file in info.siblings if file.rfilename.endswith(".safetensors")}
if not expected:
    raise ValueError("The selected checkpoint has no verified weight shards")
snapshot = Path(snapshot_download(model, revision=info.sha, token=False,
                                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]))
if snapshot.name != info.sha:
    raise ValueError("Qwen checkpoint resolved to a different revision")
for name, digest in expected.items():
    with (snapshot / name).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"Weight hash differs from the pinned release: {name}")
receipt = {"model": model, "revision": info.sha, "slurm_job": os.environ["SLURM_JOB_ID"], "weights_sha256": expected,
           "weight_bytes": sum((snapshot / name).stat().st_size for name in expected)}
with Path("qwen-teacher-weight-receipt.json").open("x") as stream:
    json.dump(receipt, stream, indent=2)
    stream.write("\n")
print(json.dumps(receipt), flush=True)
PY
