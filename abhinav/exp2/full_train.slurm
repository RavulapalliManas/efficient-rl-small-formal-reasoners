#!/usr/bin/env bash
#SBATCH --job-name=lean-full-train
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=full-train-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project directory}"
export PATH="$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin:$PATH"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
run_dir="$PWD/full-train"
mkdir -p "$run_dir"
exec 9>"$run_dir/run.lock"
flock -n 9 || { echo "Full training is already running."; exit 1; }

"$python" -u build_full_traces.py --repo "$PWD/repo" --lean "$(command -v lean)" \
  --repl "$PWD/repl-v4.10.0-rc1/.lake/build/bin/repl" --mathlib "$PWD/mathlib4" \
  --model "$PWD/student-qwen05b-7ae5576" --splits "$PWD/frozen-splits-20261201" \
  --output "$run_dir/data" --workers 4
bash train_full_sft.sh "$run_dir/data" "$run_dir/student"
