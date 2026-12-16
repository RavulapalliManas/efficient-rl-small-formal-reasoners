#!/usr/bin/env bash
# Run from Bash inside an authorized Ashoka Slurm allocation.
set -euo pipefail

: "${SLURM_JOB_ID:?Run this setup inside an authorized Slurm allocation}"
venv_dir="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}"
if [[ -e "$venv_dir" && ! -f "$venv_dir/pyvenv.cfg" ]]; then
  printf 'Expected a Python virtual environment at %s\n' "$venv_dir" >&2
  exit 1
fi

if [[ ! -f "$venv_dir/pyvenv.cfg" ]]; then
  mkdir -p "$(dirname "$venv_dir")"
  python3 -m venv "$venv_dir"
fi

python="$venv_dir/bin/python"
"$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Use Python 3.12 for this project.")'
"$python" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
"$python" -m pip install 'transformers==4.57.1' 'trl==0.24.0' 'tensorboardX>=2.6,<3' 'ijson>=3.4,<4'
"$python" -m pip check
"$python" -m pip freeze > "$venv_dir/requirements-resolved.txt"
printf 'Environment ready at %s\n' "$venv_dir"
