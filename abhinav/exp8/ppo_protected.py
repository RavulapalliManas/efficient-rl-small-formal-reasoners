#!/usr/bin/env python3
"""Export frozen Qwen3.5 policies and compare matched protected Lean TEST attempts."""
import argparse
import gzip
import json
from pathlib import Path

ARMS = ("ppo", "grpo", "sft")
PHASES = ("primary", "context")


def read(path):
    return json.loads(path.read_text())


def save(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)


def prepare(project, experiment, export, output):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    from repeat_rl import load
    from rl_smoke import release_cuda
    from teacher_audit import digest

    base = project / "abhinav/exp3/run-2313/student/final"
    base_hash = digest(base / "model.safetensors")
    receipt = {"sft": {"path": str(base), "sha256": base_hash}}
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    for arm, root in (("ppo", experiment / "ppo-full"), ("grpo", experiment / "full-rl-2443/grpo")):
        training = read(root / "inputs.json")
        if training["checkpoint"] != str(base) or training["weights_sha256"] != base_hash:
            raise RuntimeError(f"{arm} used a different SFT checkpoint")
        path = root / "round-08/projections.safetensors"
        projection_hash = digest(path)
        if projection_hash != read(root / "training_complete.json")["projection_sha256"]:
            raise RuntimeError(f"{arm} final projections differ from their completion receipt")

        weights = load_file(path)
        model, params = load(base, weights)
        del model, params
        release_cuda()
        model = AutoModelForMultimodalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
        model.load_state_dict(weights, strict=False)
        model.save_pretrained(export / arm)
        tok.save_pretrained(export / arm)
        del model
        receipt[arm] = {"path": str(path), "sha256": projection_hash}
    save(output / "checkpoints.json", receipt)
    print(json.dumps(receipt), flush=True)


def panel_without_paths(panel):
    return {key: value for key, value in panel.items() if key not in {"model_path", "setup_retry_of"}}


def attempts(directory, panel):
    allowed = {row["problem_id"] for row in panel["rows"]}
    records = {}
    path = directory / "trained.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            problem = row["problem_id"]
            if problem not in allowed or not isinstance(row["accepted"], bool):
                raise RuntimeError(f"Invalid attempt in {path}: {problem}")
            slots = records.setdefault(problem, {})
            if row["slot"] in slots:
                raise RuntimeError(f"Duplicate attempt for {problem} in {path}")
            slots[row["slot"]] = row["accepted"]
    if any(set(slots) != {1, 2, 3, 4} for slots in records.values()):
        raise RuntimeError(f"Missing attempt slots in {path}")
    roots = {row["problem_id"] for row in read(directory / "summary.json")["root_rejections"]}
    if set(records) != allowed - roots:
        raise RuntimeError(f"Incorrect coverage in {path}")
    return records


def score(records, selected):
    first = sorted(problem for problem in selected if records.get(problem, {}).get(1))
    four = sorted(problem for problem in selected if any(records.get(problem, {}).values()))
    n = len(selected)
    return dict(n=n, solved_at_1=first, solved_at_4=four, first=len(first), four=len(four),
                pass_at_1=len(first) / n if n else None, pass_at_4=len(four) / n if n else None)


def compare(project, output):
    references = {
        "primary": read(project / "protected-test-2303/panel.json"),
        "context": read(project / "protected-test-setup-2306/panel.json"),
    }
    records = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for phase in PHASES:
            path = output / f"{arm}-{phase}"
            panel = read(path / "panel.json")
            if panel_without_paths(panel) != panel_without_paths(references[phase]):
                raise RuntimeError(f"Panel, sampling or proof budget differs: {arm} {phase}")
            stage = attempts(path, panel)
            if records[arm].keys() & stage.keys():
                raise RuntimeError(f"{arm} contains duplicate problems across the two passes")
            records[arm].update(stage)

    rows = references["primary"]["rows"]
    published = {row["problem_id"] for row in rows}
    if len(published) != 2316:
        raise RuntimeError("Expected the frozen 2,316-problem union")
    common = set.intersection(*(set(rows) for rows in records.values()))
    if not common:
        raise RuntimeError("No shared scorable problems")
    views = {
        name: {row["problem_id"] for row in rows if name in row["sets"]}
        for name in ("general", "number_theory")
    }
    views["unique_union"] = published
    result = dict(published_union=len(published), common_scorable=len(common),
                  unscorable_in_one_or_more_models=sorted(published - common), models={})
    for arm, predictions in records.items():
        result["models"][arm] = dict(
            scorable=len(predictions),
            common={name: score(predictions, ids & common) for name, ids in views.items()},
            published={name: score(predictions, ids) for name, ids in views.items()},
        )
        union = result["models"][arm]["common"]["unique_union"]
        print(f"{arm}: pass@1 {union['first']}/{union['n']}, pass@4 {union['four']}/{union['n']}", flush=True)
    save(output / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "compare"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.experiment is None or args.export is None:
            parser.error("prepare requires --experiment and --export")
        prepare(args.project, args.experiment, args.export, args.output)
    else:
        compare(args.project, args.output)
