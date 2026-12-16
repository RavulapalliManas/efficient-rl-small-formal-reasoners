#!/usr/bin/env bash
#SBATCH --job-name=exp3-storage-check
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=2G
#SBATCH --cpus-per-task=2
#SBATCH --time=00:03:00
#SBATCH --output=exp3-storage-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
printf 'Home and scratch locations\n'
for path in "$PWD" "${SLURM_TMPDIR:-}" "${TMPDIR:-}" /scratch /raid/scratch /tmp /raid; do
  if [[ -n "$path" && -d "$path" ]]; then
    ls -ld "$path"
    df -hT "$path" | tail -1
    if [[ -w "$path" ]]; then printf 'write permitted: %s\n' "$path"; fi
  fi
done
printf 'Quota\n'
if command -v quota >/dev/null; then quota -s || true; fi
if command -v xfs_quota >/dev/null; then xfs_quota -c "quota -u $USER" "$HOME" || true; fi
printf 'Space by experiment and cache\n'
du -sh "$HOME/.cache"/* "$HOME/.venvs"/* "$PWD"/* "$PWD/../../full-train" "$PWD/../../student-qwen05b-7ae5576" 2>/dev/null | sort -h || true
