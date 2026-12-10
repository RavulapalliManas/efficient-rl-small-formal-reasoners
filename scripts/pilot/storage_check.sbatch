#!/bin/bash
#SBATCH --job-name=rl-grader-quota
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=/tmp/rl-course-pilot-storage-%j.log
#SBATCH --error=/tmp/rl-course-pilot-storage-%j.err

set -eu
quota -s || true
df -h "$HOME" /tmp
python3 - <<'PY'
from pathlib import Path
import json

home = Path.home()
study = home / 'projects/rl-course/kimina-dev-v1'
start = (study / 'bootstrap.sbatch').stat().st_mtime
stop = (study / 'bootstrap-v2.sbatch').stat().st_mtime
rows = []
for path in (home / '.cache/pip/http-v2').rglob('*.body'):
    state = path.stat()
    if start <= state.st_mtime <= stop and state.st_size >= 2**20:
        rows.append({'path': str(path), 'bytes': state.st_size, 'mtime': state.st_mtime})
print(json.dumps({'window': [start, stop], 'candidate_bytes': sum(r['bytes'] for r in rows),
                  'candidates': sorted(rows, key=lambda r: -r['bytes'])}, indent=2))
PY
