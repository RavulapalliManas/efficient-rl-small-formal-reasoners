#!/usr/bin/env bash
#SBATCH --job-name=lean-rl-test
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --mem=40G
#SBATCH --cpus-per-task=6
#SBATCH --time=30:00:00
#SBATCH --output=rl-protected-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
project="$(realpath ../..)"
export PATH="$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin:$PATH"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
run="$PWD/protected-$SLURM_JOB_ID"
export_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lean-rl-test-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$export_dir"' EXIT
mkdir "$run"
"$python" - "$project" "$export_dir" "$run" <<'PY'
import json
from pathlib import Path
import sys
from safetensors.torch import load_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from teacher_audit import digest

project, output, run = map(Path, sys.argv[1:])
exp4 = project / "abhinav/exp4"
old = json.loads((exp4 / "curriculum-2397/inputs.json").read_text())
new = json.loads((exp4 / "revised-2405/inputs.json").read_text())
base = Path(old["student"])
if digest(base / "model.safetensors") != old["student_weights_sha256"] or old["student_weights_sha256"] != new["student_weights_sha256"]:
    raise RuntimeError("The controls and RL weights must share the original SFT model")
receipt = {"sft": {"path": str(base), "sha256": old["student_weights_sha256"]}}
tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
for arm, rel in (("revised_teacher", "revised-2405/round-08/teacher.safetensors"),
                 ("terminal_only", "curriculum-2397/round-08/terminal.safetensors")):
    path = exp4 / rel
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
    weights = load_file(path)
    expected = {f"model.layers.{i}.self_attn.{proj}.{k}"
                for i in range(model.config.num_hidden_layers - 2, model.config.num_hidden_layers)
                for proj in ("q_proj", "v_proj")
                for k, _ in getattr(model.model.layers[i].self_attn, proj).named_parameters()}
    if weights.keys() != expected:
        raise RuntimeError(f"Unexpected projection keys in {path}")
    model.load_state_dict(weights, strict=False)
    model.save_pretrained(output / arm)
    tok.save_pretrained(output / arm)
    receipt[arm] = {"path": str(path), "sha256": digest(path)}
    del model
receipt["sft_controls"] = [str(project / name) for name in ("protected-test-2303", "protected-test-setup-2306")]
(run / "checkpoints.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt), flush=True)
PY

common=(--repl-workers 3 --repo "$project/repo" --lean "$(command -v lean)" --mathlib "$project/mathlib4"
  --repl "$project/repl-v4.10.0-rc1/.lake/build/bin/repl" --base "$project/student-qwen05b-7ae5576")
for arm in revised_teacher terminal_only; do
  echo "Protected TEST primary pass for $arm"
  "$python" -u evaluate_protected.py "${common[@]}" --trained "$export_dir/$arm" \
    --output "$run/$arm-primary" 2>&1 | tee "$run/$arm-primary.log"
  echo "Protected TEST context recovery for $arm"
  "$python" -u evaluate_protected.py "${common[@]}" --trained "$export_dir/$arm" \
    --setup-retry "$project/protected_test_setup_contexts.json" --setup-retry-from "$run/$arm-primary" \
    --setup-retry-reference-panel "$project/protected-test-2303/panel.json" \
    --output "$run/$arm-context" 2>&1 | tee "$run/$arm-context.log"
done

"$python" - "$project" "$run" <<'PY'
from pathlib import Path
import sys
import json

project, run = map(Path, sys.argv[1:])
prior = project / "protected-test-2303"
recovery = project / "protected-test-setup-2306"
panels = {d.name: json.loads((d / "panel.json").read_text()) for d in (prior, recovery)}
setup = {
    "sft": (prior, recovery),
    "terminal_only": (run / "terminal_only-primary", run / "terminal_only-context"),
    "revised_teacher": (run / "revised_teacher-primary", run / "revised_teacher-context"),
}
groups = {a: {} for a in setup}
for arm, dirs in setup.items():
    for directory, reference in zip(dirs, (prior, recovery)):
        panel = json.loads((directory / "panel.json").read_text())
        checked = panels[reference.name]
        assert {k:v for k,v in panel.items() if k not in ("model_path","setup_retry_of")} == {
            k:v for k,v in checked.items() if k not in ("model_path","setup_retry_of")}
        rows = {r["problem_id"] for r in panel["rows"]}
        records = {}
        with (directory / "trained.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                assert row["problem_id"] in rows
                slots = records.setdefault(row["problem_id"], {})
                assert row["slot"] not in slots
                slots[row["slot"]] = row["accepted"]
        assert all(set(slots) == {1, 2, 3, 4} for slots in records.values())
        assert not records.keys() & groups[arm].keys()
        groups[arm].update(records)

published = {r["problem_id"] for r in panels[prior.name]["rows"]}
sets = {label: {r["problem_id"] for r in panels[prior.name]["rows"] if label in r["sets"]}
        for label in ("general", "number_theory")}
sets["unique_union"] = published
common = set.intersection(*(set(g) for g in groups.values()))

def score(records, ids):
    first = sorted(pid for pid in ids if records.get(pid, {}).get(1))
    four = sorted(pid for pid in ids if any(records.get(pid, {}).values()))
    return dict(n=len(ids), first=len(first), four=len(four), pass_at_1=len(first)/len(ids) if ids else None,
                pass_at_4=len(four)/len(ids) if ids else None, solved_at_1=first, solved_at_4=four)

results = {
    "published_union": len(published), "common_scorable": len(common),
    "models": {arm: {"scorable": len(records),
                     "common": {label: score(records, ids & common) for label, ids in sets.items()},
                     "published": {label: score(records, ids) for label, ids in sets.items()}}
               for arm, records in groups.items()}
}
(run / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
for model, report in results["models"].items():
    s = report["common"]["unique_union"]
    print(f"{model}: pass@1 {s['first']}/{s['n']}, pass@4 {s['four']}/{s['n']}")
PY
