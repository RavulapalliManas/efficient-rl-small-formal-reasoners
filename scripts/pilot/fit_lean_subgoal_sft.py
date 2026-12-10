"""Fit from the original checkpoint on the prepared, paired Lean-subgoal targets."""

import argparse
import json
import os
from pathlib import Path

from grader_pilot import read_rows
from whole_proof_sft import digest_file, save, train


def check_input(directory, model, summary):
    revised = directory / model
    info = json.loads((revised / "input-config.json").read_text())
    baseline = directory.parent / ("sft-expanded-20261203-a" if model == "qwen" else "ouro-sft-expanded-20261203-a")
    baseline_config = json.loads((baseline / "run-config.json").read_text())["protocol"]
    baseline_fit = json.loads((baseline / "sft-summary.json").read_text())
    original_rows, revised_rows = baseline / "sft-train.jsonl", revised / "sft-train.jsonl"
    if (info["training"] != baseline_config or info["revision"] != baseline_fit["revision"]
            or info["expected_optimizer_steps"] != baseline_fit["optimizer_steps"]
            or info["archived_rows_sha256"] != digest_file(original_rows)
            or summary["rows_sha256"][model] != digest_file(revised_rows)):
        raise ValueError("The prepared comparison changed its archived fit or training schedule")
    plan_path = directory / "verified-plans.jsonl"
    plans = read_rows(plan_path) if plan_path.is_file() else []
    planned = {row["id"] for row in plans}
    if not plans:
        raise ValueError("The preparation produced no grounded planning targets")
    if len(planned) != len(plans) or any(plan["subsequent"]["status"] != "state" or plan["full_proof"]["status"] != "accepted" for plan in plans):
        raise ValueError("The changed targets include an unsupported or duplicated proof transition")
    delimiter = info["thinking_delimiter"]
    changed_rows = set()
    for old, new in zip(read_rows(original_rows), read_rows(revised_rows), strict=True):
        if {k: v for k, v in old.items() if k != "target_tokens"} != {k: v for k, v in new.items() if k != "target_tokens"}:
            raise ValueError("A revised target changed its example metadata or prompt")
        if old["target_tokens"] != new["target_tokens"]:
            changed_rows.add(old["id"])
            before, after = old["target_tokens"], new["target_tokens"]
            if (before.count(delimiter) != 1 or after.count(delimiter) != 1
                    or before[before.index(delimiter):] != after[after.index(delimiter):]):
                raise ValueError("A changed plan altered the archived Lean code or EOS")
    if changed_rows != planned:
        raise ValueError("The changed examples do not match the verified planning records")
    return info


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("qwen", "ouro"))
    args = parser.parse_args()
    root = Path.cwd()
    directory = root / "sft-lean-subgoal-20261203-b"
    summary = json.loads((directory / "summary.json").read_text())
    info = check_input(directory, args.model, summary)
    run = directory / args.model
    config = info["training"]
    if args.model == "qwen":
        save(run / "run-config.json", {"protocol": config, "revision": info["revision"],
             "slurm_job": os.environ["SLURM_JOB_ID"], "panel_sha256": summary["panel_sha256"]})
        train(run, config, info["revision"])
    else:
        from ouro_sft import fit_ouro

        fit_ouro(root, run, directory / "qwen", config, prepared=True)
    outcome = json.loads((run / "sft-summary.json").read_text())
    if outcome["optimizer_steps"] != info["expected_optimizer_steps"] or outcome["revision"] != info["revision"]:
        raise ValueError("The saved adapter changed the registered fit schedule or revision")


if __name__ == "__main__":
    main()
