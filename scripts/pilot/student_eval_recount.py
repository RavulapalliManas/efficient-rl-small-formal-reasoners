"""Bind the frozen evaluation episodes and reconstruct matched policy results."""

from collections import Counter
import argparse
import json
import os
from pathlib import Path

from grader_pilot import read_rows, write_row
from whole_proof_sft import digest_file, save


def load(root, model, arm):
    run = root / f"dev-{model}-rl-{arm}-20261203-a"
    config = json.loads((run / "run-config.json").read_text())
    path = run / "outcomes.jsonl"
    rows = read_rows(path)
    episode_keys = [(row["scope"], row["id"], row["seed"]) for row in rows]
    if len(episode_keys) != len(set(episode_keys)):
        raise ValueError(f"An evaluation episode appears twice in {arm}")
    return config, {key: row for key, row in zip(episode_keys, rows, strict=True)}, digest_file(path)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen", "ouro"), default="qwen")
    parser.add_argument("--baseline", choices=("sft", "terminal", "terminal_balanced"), default="sft")
    parser.add_argument("--reward", choices=("terminal", "terminal_balanced", "lean_local", "lean_progress", "measured_progress", "teacher_progress"),
                        default="terminal")
    args = parser.parse_args()
    baseline, reward = args.baseline, args.reward
    if baseline == reward:
        parser.error("Choose two different policy arms")
    root = Path.cwd()
    comparison = "comparison" if (baseline, reward) == ("sft", "terminal") else f"{baseline}-vs-{reward}"
    run = root / f"dev-{args.model}-rl-{comparison}-20261203-a"
    base, left, left_hash = load(root, args.model, baseline)
    policy, right, right_hash = load(root, args.model, reward)
    for key in ("config", "actor", "train_holdout"):
        if base[key] != policy[key]:
            raise ValueError(f"Evaluation configurations differ at {key}")
    config = base["config"]
    expected = {("train_holdout_anchor", item, seed)
                for item in base["train_holdout"] for seed in config["holdout_seeds"]}
    expected.update(("whole_dev", item, config["dev_seed"]) for item in config["dev_ids"])
    if left.keys() != expected or right.keys() != expected:
        raise ValueError("Evaluation episode IDs differ from the frozen manifest")
    run.mkdir()
    counts = {scope: {baseline: Counter(), reward: Counter(), "paired": Counter(),
                      "generation_seconds": {baseline: 0.0, reward: 0.0}}
              for scope, _, _ in expected}
    for key in sorted(expected):
        before, after = left[key], right[key]
        for field in ("statement", "group", "prompt", "suffix_budget"):
            if before[field] != after[field]:
                raise ValueError(f"The paired episode {key} differs at {field}")
        scope, item, seed = key
        state = counts[scope]
        paired = ((baseline, before), (reward, after))
        verdicts = {arm: row["verdict"]["status"] for arm, row in paired}
        for arm, row in paired:
            state[arm][verdicts[arm]] += 1
            state["generation_seconds"][arm] += row["generation_seconds"]
        transition = f"{verdicts[baseline]} -> {verdicts[reward]}"
        state["paired"][transition] += 1
        write_row(run / "pairs.jsonl", {"scope": scope, "id": item, "group": before["group"], "seed": seed,
                  "verdicts": verdicts, "suffix_budget": before["suffix_budget"]})
    report = {"artifact_sha256": {baseline: left_hash, reward: right_hash},
              "adapter_sha256": {baseline: base["adapter_sha256"], reward: policy["adapter_sha256"]},
              "cases": counts, "slurm_job": os.environ["SLURM_JOB_ID"]}
    save(run / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
