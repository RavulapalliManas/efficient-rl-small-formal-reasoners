#!/bin/bash
#SBATCH --job-name=rl-grader-dev
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:45:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/cache/hf"
export PYTHONPATH="$PWD/cache/python-v2${PYTHONPATH:+:$PYTHONPATH}"
runtime="$HOME/projects/mlsys/.venv/bin/python"

grammar="$PWD/cache/teacher-grammar-v2"
if [[ ! -d "$grammar" ]]; then
    stage="${grammar}-${SLURM_JOB_ID}"
    mkdir "$stage"
    cp -a cache/teacher-grammar-v1-2342/. "$stage/"
    "$runtime" - "$stage/lmformatenforcer/integrations/transformers.py" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1])
actual = source.read_text()
old = "from transformers.tokenization_utils import PreTrainedTokenizerBase"
new = "from transformers.tokenization_utils_base import PreTrainedTokenizerBase"
if actual.count(old) != 1:
    raise ValueError("The installed LM Format Enforcer source differs from the known release")
source.write_text(actual.replace(old, new))
PY
    PYTHONPATH="$stage:$PYTHONPATH" "$runtime" -c 'from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn'
    mv "$stage" "$grammar"
fi
export PYTHONPATH="$grammar:$PYTHONPATH"
sha256sum "$grammar/lmformatenforcer/integrations/transformers.py"

run="$PWD/dev-20261203-graph-a"
cp graph-v1/graph_pilot.py "$run/teacher_runner.py"
"$runtime" graph-v1/graph_pilot.py review --root "$PWD" --run "$run"
"$runtime" graph-v1/graph_pilot.py recount --root "$PWD" --run "$run"
