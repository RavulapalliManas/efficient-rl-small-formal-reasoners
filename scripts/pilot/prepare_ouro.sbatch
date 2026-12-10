#!/bin/bash
#SBATCH --job-name=rl-ouro-setup
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
runtime="$HOME/projects/mlsys/.venv/bin/python"
ouro_runtime="$PWD/cache/ouro-python-v1"
if [[ ! -d "$ouro_runtime" ]]; then
    stage="${ouro_runtime}-${SLURM_JOB_ID}"
    "$runtime" -m pip install --disable-pip-version-check --progress-bar off --no-deps --target "$stage" \
        'transformers==4.54.1' 'tokenizers==0.21.4' 'huggingface-hub==0.36.0' \
        'requests==2.32.5' 'urllib3==2.6.3' 'charset-normalizer==3.4.4' 'certifi==2025.11.12' 'idna==3.11'
    PYTHONPATH="$stage:$PWD/cache/python-v2" "$runtime" -c 'from transformers import AutoTokenizer; from huggingface_hub import HfApi'
    mv "$stage" "$ouro_runtime"
fi
export PYTHONPATH="$ouro_runtime:$PWD/cache/python-v2"

"$runtime" - <<'PY'
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer, __version__

model = "ByteDance/Ouro-1.4B-Thinking"
release = "3aaa2224253a92ca45cf2e3d427c360e1ef9c93d"
weights = "model.safetensors"
info = HfApi().model_info(model, revision=release, token=False, files_metadata=True)
if info.sha != release:
    raise ValueError("The model hub did not resolve the reviewed release")
expected = next(file.lfs.sha256 for file in info.siblings if file.rfilename == weights)
files = [weights, "config.json", "configuration_ouro.py", "modeling_ouro.py", "tokenizer.json",
         "tokenizer_config.json", "merges.txt", "special_tokens_map.json", "vocab.json"]
snapshot = Path(snapshot_download(model, revision=info.sha, allow_patterns=files, token=False))
if snapshot.name != info.sha:
    raise ValueError("The model download did not use the resolved revision")

hashes = {}
for name in files:
    with (snapshot / name).open("rb") as handle:
        hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
if hashes[weights] != expected:
    raise ValueError("The checkpoint differs from the model hub weight digest")
config = json.loads((snapshot / "config.json").read_text())
if config["total_ut_steps"] != 4 or config["early_exit_threshold"] != 1.0:
    raise ValueError("Unexpected Ouro recurrent settings")
tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
message = [{"role": "user", "content": "Prove the stated theorem."}]
thinking = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=True)
disabled = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
closure = tokenizer.encode("</think>", add_special_tokens=False)
suffix = thinking.removeprefix(disabled)
if (not thinking.startswith(disabled) or suffix.strip() not in ("<think>", r"<think>\n")
        or "<think>" in disabled or len(closure) != 1):
    raise ValueError("The pinned tokenizer did not produce the expected thinking boundary")
receipt = {"slurm_job": os.environ["SLURM_JOB_ID"], "model": model, "revision": info.sha,
           "transformers": __version__, "recurrent_passes": config["total_ut_steps"],
           "early_exit_threshold": config["early_exit_threshold"], "thought_closure_tokens": closure,
           "rendered_thinking_suffix": suffix,
           "sha256": hashes, "weight_bytes": (snapshot / weights).stat().st_size}
with Path("ouro-weight-receipt.json").open("x") as stream:
    json.dump(receipt, stream, indent=2)
    stream.write("\n")
print(json.dumps(receipt), flush=True)
PY
