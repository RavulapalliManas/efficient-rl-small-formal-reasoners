#!/usr/bin/env bash
#SBATCH --job-name=lean-protected-test
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=protected-test-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin:$PATH"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python="$HOME/.venvs/lean-prover-b200/bin/python"
resume_args=()
if [[ $# -gt 0 ]]; then
  if [[ $# -ne 1 || ! $1 =~ ^[0-9]+$ ]]; then
    echo "Usage: bash protected_test.slurm [previous_job_id]" >&2
    exit 2
  fi
  resume_args=(--prior-output "$PWD/protected-test-$1" --prior-log "$PWD/protected-test-$1.log")
fi
"$python" -u evaluate_test.py --repl-workers 3 --repo "$PWD/repo" --lean "$(command -v lean)" \
  --mathlib "$PWD/mathlib4" --repl "$PWD/repl-v4.10.0-rc1/.lake/build/bin/repl" \
  --base "$PWD/student-qwen05b-7ae5576" --trained "$PWD/full-train/student/final" \
  --output "$PWD/protected-test-$SLURM_JOB_ID" "${resume_args[@]}"

"$python" - "$PWD/protected-test-$SLURM_JOB_ID" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
report = json.loads((root / "summary.json").read_text())
assert report["panel_size"] == 2316
rows = ["## Protected test results", "",
        "The final trained 0.5B model got four tries per problem. Pass@1 counts solves on the first try. Pass@4 counts solves in any of four tries.", "",
        "| Test set | Scored / listed | Pass@1 | Pass@4 |",
        "| --- | ---: | ---: | ---: |"]
for key, name in (("general", "General"), ("number_theory", "Number theory"), ("unique_union", "Combined, distinct problems")):
    score = report["scores"][key]
    n = score["eligible"]
    cells = [f'{len(score["solved_at_"+str(k)])}/{n} ({score["pass_at_"+str(k)]:.1%})' if n else "unavailable" for k in (1,4)]
    rows.append(f'| {name} | {n}/{score["published"]} | {cells[0]} | {cells[1]} |')
rows += ["", "The two lists share 241 problems. The combined row counts each of those once.",
         f"The individual tries and full results are in {root}."]
crashes = report["action_outcomes"].get("crash", 0)
timeouts = report["action_outcomes"].get("timeout", 0)
if crashes or timeouts:
    rows += ["", f"Lean stopped {crashes} attempts with a process failure and {timeouts} with a timeout. "
                 "These attempts count as unsuccessful."]
readme = Path("README.md")
start, end = "<!-- protected-test-results -->", "<!-- /protected-test-results -->"
section = start + "\n" + "\n".join(rows) + "\n" + end
old = readme.read_text()
if start in old and end in old:
    before, tail = old.split(start, 1)
    _, after = tail.split(end, 1)
    new = before + section + after
else:
    new = old.rstrip() + "\n\n" + section + "\n"
temp = readme.with_suffix(".protected-test.tmp")
temp.write_text(new)
temp.replace(readme)
PY
