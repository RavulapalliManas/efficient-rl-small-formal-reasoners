#!/usr/bin/env bash
#SBATCH --job-name=lean-prover-setup
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --time=00:45:00
#SBATCH --output=lean-setup-%j.out
#SBATCH --error=lean-setup-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the B200 script directory}"
bash setup_python.sh
"${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python" - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-8B",
    revision="b968826d9c46dd6066d109eabc6255188de91218",
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    max_workers=2,
)
PY
