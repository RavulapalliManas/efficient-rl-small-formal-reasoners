#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then echo "Usage: $0 DATA_DIR OUTPUT_DIR" >&2; exit 2; fi
project="$(pwd -P)"
: "${SLURM_JOB_ID:?Run inside an approved Slurm allocation}"
data="$(realpath "$1")"
output="$(realpath -m "$2")"
repo="$project/repo"
model="$project/student-qwen05b-7ae5576"
evaluator="$project/evaluate_dev.py"
python="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
config="$output/config.json"
train="$data/sft_train.jsonl"
val="$data/sft_val.jsonl"
dev="$project/dev-comparison"
devlog="$project/dev-comparison.log"

for required in "$repo/scripts/train/run_sft.py" "$model" "$train" "$val" "$evaluator" "$dev/panel.json" "$devlog" "$python" "$project/mathlib4"; do
  [[ -e "$required" ]] || { echo "Required input missing: $required" >&2; exit 1; }
done
[[ -d "$output" || ! -e "$output" ]] || { echo "Output path is not a directory: $output" >&2; exit 1; }
mkdir -p "$output"
export HF_HUB_OFFLINE=1

if [[ -e "$config" ]]; then
  "$python" - "$config" "$train" "$val" <<'PY'
import hashlib, json, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
for key, path in (("train_sha256", Path(sys.argv[2])), ("val_sha256", Path(sys.argv[3]))):
    if cfg.get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
        raise SystemExit(f"Existing config input mismatch: {key}; refusing reuse")
PY
else
  [[ ! -e "$output/run.json" ]] || { echo "run.json exists without config.json; refusing inconsistent output" >&2; exit 1; }
  "$python" - "$repo" "$model" "$train" "$val" "$config" <<'PY'
import hashlib, json, math, sys
from pathlib import Path
repo, model, train_path, val_path, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo / "scripts" / "train"))
from rl_components import SFTDataset
from transformers import AutoTokenizer
train, val = SFTDataset.from_jsonl(train_path), SFTDataset.from_jsonl(val_path)
if not train.records or not val.records: raise SystemExit("Training and validation data must be nonempty")
tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
train_tokens = train.validate_token_budget(tok, 2048, 256)
val.validate_token_budget(tok, 2048, 256)
n = len(train.records)
steps = math.ceil(n / 8)
total_tokens = sum(train_tokens)
schedule = []
for pct in (25, 50, 75, 100):
    step = max(1, math.ceil(steps * pct / 100))
    schedule.append({"percent": pct, "optimizer_step": step})
cfg = {"seed": 20261201, "learning_rate": 0.00001, "warmup_ratio": 0.0,
       "epochs": 1, "batch_size": 1, "grad_accum": 8, "max_length": 2048,
       "max_action_tokens": 256, "gradient_checkpointing": True,
       "logging_steps": max(1, steps // 20), "eval_steps": steps,
       "eval_rows": len(val.records), "max_steps": -1,
       "milestone_steps": sorted(set(x["optimizer_step"] for x in schedule if x["percent"] < 100)),
       "train_rows": n, "train_total_tokens": total_tokens, "milestones": schedule,
       "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
       "val_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest()}
out.write_text(json.dumps(cfg, indent=2) + "\n")
print(json.dumps({"train_rows": n, "optimizer_steps": steps, "milestones": schedule}, indent=2), flush=True)
PY
fi

if [[ -f "$output/run.json" ]]; then
  echo "Training already complete; verifying its data receipt."
  "$python" - "$output/run.json" "$config" <<'PY'
import json, sys
from pathlib import Path
run, cfg = json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text())
if run.get("input_receipt", {}).get("config_sha256") != __import__("hashlib").sha256(Path(sys.argv[2]).read_bytes()).hexdigest():
    raise SystemExit("Saved run config receipt mismatch")
PY
elif [[ -e "$output/input_receipt.json" || -d "$output/final" || -n "$(find "$output" -maxdepth 1 -type d -name 'checkpoint-*' -print -quit)" ]]; then
  echo "Training output is partial; run_sft.py cannot resume safely. Preserve it and choose a fresh output directory." >&2
  exit 1
else
  echo "Starting one-epoch SFT from the original model."
  "$python" -u "$repo/scripts/train/run_sft.py" --config "$config" --data "$data" --model "$model" --output "$output"
fi

lean="${LEAN_BIN:-$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin/lean}"
repl="${LEAN_REPL_BIN:-$project/repl-v4.10.0-rc1/.lake/build/bin/repl}"
[[ -x "$lean" && -x "$repl" ]] || { echo "Pinned Lean or REPL missing" >&2; exit 1; }

"$python" - "$output" <<'PY2' > "$output/checkpoints.tsv"
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
cfg = json.loads((root / "config.json").read_text())
run = json.loads((root / "run.json").read_text())
assert run["global_steps"] == cfg["milestones"][-1]["optimizer_step"], "Unexpected number of updates"
for mark in cfg["milestones"]:
    pct = mark["percent"]
    name = "final" if pct == 100 else f'checkpoint-{mark["optimizer_step"]}'
    if not (root / name / "model.safetensors").is_file():
        raise SystemExit(f"Missing checkpoint {name}")
    print(f"{pct}\t{name}")
PY2
if [[ "${SFT_TRAIN_ONLY:-0}" == 1 ]]; then
  exit 0
fi

# Run the final checkpoint first, then the earlier saved points.
{ tail -1 "$output/checkpoints.tsv"; head -n -1 "$output/checkpoints.tsv"; } |
while IFS=$'\t' read -r pct name; do
  evalout="$output/dev-$pct"
  if [[ -f "$evalout/summary.json" ]]; then
    continue
  elif [[ -e "$evalout" ]]; then
    echo "Incomplete evaluation at $evalout; resume it explicitly." >&2
    exit 1
  fi
  echo "DEV evaluation at $pct% of the training updates."
  "$python" -u "$evaluator" --repo "$repo" --repl "$repl" --lean "$lean" \
    --mathlib "$project/mathlib4" --base "$model" --trained "$output/$name" --output "$evalout" \
    --prior-output "$dev" --prior-log "$devlog" --prior-arms base --repl-workers 3 \
    2>&1 | tee "$output/dev-$pct.log"
done
"$python" - "$output" "$data" "$project/README.md" <<'PY'
import json
import os
import sys
from pathlib import Path

student, data, readme = map(Path, sys.argv[1:])
manifest = json.loads((data / "manifest.json").read_text())
run = json.loads((student / "run.json").read_text())
counts = manifest["example_counts"]
lines = [
    "## Full TRAIN experiment",
    "",
    f"B200 job **{os.environ['SLURM_JOB_ID']}** checked all "
    f"**{manifest['inputs']['eligible_count']:,} eligible TRAIN problems**. "
    f"Lean verified {manifest['results'].get('verified', 0):,} proofs. "
    f"We trained the original 0.5B model on {counts['train_rows']:,} next-move examples "
    f"from {counts['train_proofs']:,} proofs.",
    "",
    "Both models attempted the same 96 DEV problems. Pass@1 counts proofs finished on the first try. "
    "Pass@4 counts proofs finished in any of four tries. Lean checked each complete proof.",
    "",
    "| Model | Pass@1 | Pass@4 |",
    "| --- | ---: | ---: |",
]

def row(label, result):
    n = result["eligible"]
    one, four = len(result["solved_at_1"]), len(result["solved_at_4"])
    assert n == 96
    return f"| {label} | {one}/{n} ({one/n:.1%}) | {four}/{n} ({four/n:.1%}) |"

scores = {p: json.loads((student / f"dev-{p}" / "summary.json").read_text())["scores"]
          for p in (25, 50, 75, 100)}
base = scores[100]["base"]
lines.append(row("Original 0.5B", base))
for pct in (25, 50, 75, 100):
    assert scores[pct]["base"] == base
    lines.append(row(f"Trained, {pct}% of updates", scores[pct]["trained"]))
gain = len(scores[100]["trained"]["solved_at_4"]) - len(base["solved_at_4"])
if gain > 0:
    explanation = f"The final model finished {gain} more problems than the original with four tries."
elif gain < 0:
    explanation = f"The final model finished {-gain} fewer problems than the original with four tries."
else:
    explanation = "The final model finished the same number of problems as the original with four tries."
lines += ["", explanation, "",
          f"Saved models and scores are in `{student}`. The final model took "
          f"{run['global_steps']:,} updates. Counts by training source are in `{data / 'manifest.json'}`."]
start, stop = "<!-- full-train-results -->", "<!-- /full-train-results -->"
block = start + "\n" + "\n".join(lines) + "\n" + stop
existing = readme.read_text()
if start in existing and stop in existing:
    before, remainder = existing.split(start, 1)
    _, after = remainder.split(stop, 1)
    updated = before + block + after
else:
    updated = existing.rstrip() + "\n\n" + block + "\n"
tmp = readme.with_suffix(".tmp")
tmp.write_text(updated)
tmp.replace(readme)
PY
echo "Training and all DEV checks are complete: $output"
