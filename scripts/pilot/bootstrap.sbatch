#!/bin/bash
#SBATCH --job-name=rl-grader-setup
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=projects/rl-course/kimina-dev-v1/setup-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/setup-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "setup-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
export HF_HOME="$PWD/cache/hf"
export PIP_CACHE_DIR="$PWD/cache/pip"
python_target="$PWD/cache/python-v2"
mkdir -p cache/hf
# Reuse the site's existing CUDA wheel without changing the other course's environment.
runtime="$HOME/projects/mlsys/.venv/bin/python"
test -x "$runtime"
printf 'Checking frozen DEV rows and the pinned Lean runtime\n'
"$runtime" -c 'from grader_pilot import ROOT, stable_problems; panel, rows = stable_problems(ROOT); print(len(rows), "DEV rows", len(panel["pilot_problem_ids"]), "frozen long candidates")'
lean_status=0
bash lean/setup.sh "$PWD/cache/lean-runtime" || lean_status=$?
if [[ $lean_status == 0 ]]; then
    "$runtime" lean/verify.py "$PWD/cache/lean-runtime" "$PWD/lean-smoke-${SLURM_JOB_ID}" --smoke --backend repl-parity || lean_status=$?
fi
printf 'Lean setup and smoke exit code: %s\n' "$lean_status"
printf 'Staging the Python dependencies and frozen model revisions\n'
"$runtime" -c 'import torch; print(torch.__version__, torch.version.cuda, flush=True)'
if [[ ! -d "$python_target" ]]; then
    staging="${python_target}-${SLURM_JOB_ID}"
    timeout 400 "$runtime" -m pip install --disable-pip-version-check --progress-bar off \
        --target "$staging" 'transformers==5.3.0' 'numpy==2.4.6'
    PYTHONPATH="$staging" "$runtime" -c 'import torch; from transformers import Qwen3_5ForConditionalGeneration'
    mv "$staging" "$python_target"
fi
export PYTHONPATH="$python_target${PYTHONPATH:+:$PYTHONPATH}"
"$runtime" - <<'PY'
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
import json
from transformers import Qwen3_5ForConditionalGeneration

api = HfApi()
record = Path('model-revisions.json')
revisions = json.loads(record.read_text()) if record.is_file() else {}
for name in ('Qwen/Qwen3.5-0.8B', 'project-numina/Kimina-Prover-Distill-1.7B'):
    revision = revisions.get(name) or api.model_info(name, timeout=30).sha
    print(f'Downloading {name} at {revision}', flush=True)
    snapshot_download(name, revision=revision, max_workers=3,
                      allow_patterns=['*.json', '*.jinja', '*.safetensors', '*.txt', '*.model'])
    revisions[name] = revision
    temporary = record.with_suffix('.tmp')
    temporary.write_text(json.dumps(revisions, indent=2) + '\n')
    temporary.replace(record)
PY
exit "$lean_status"
