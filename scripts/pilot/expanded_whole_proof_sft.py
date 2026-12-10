"""Fit the shared expanded TRAIN cohort without supervising the reward-screen problems."""

import argparse
import json
import os
from pathlib import Path

from grader_pilot import ACTOR, read_rows
from whole_proof_sft import digest_file, prepare, save, train


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("qwen", "ouro"))
    args = parser.parse_args()
    root = Path.cwd()
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = {**protocol["whole_proof_sft"], **protocol["expanded_whole_proof_sft"]}
    qwen = root / "sft-expanded-20261203-a"
    panel = root / "train-unassisted-reward-check-20261203-a/cases.json"
    panel_digest = digest_file(panel)
    audits = [json.loads(line) for line in (root / "run-2398.out").read_text().splitlines() if line.startswith("{")]
    if len(audits) != 1 or audits[0]["unassisted_train_reward"]["shared_cases_sha256"] != panel_digest:
        raise ValueError("The expanded training exclusion set must match the independently audited reward panel")
    excluded = {row["group"] for row in json.loads(panel.read_text())["cases"]}

    if args.model == "ouro":
        from ouro_sft import fit_ouro

        fit_ouro(root, root / "ouro-sft-expanded-20261203-a", qwen, {**config, **protocol["ouro_sft"]})
        return

    catalogue = root / "graph-v1/train-catalogue-v4.csv"
    catalogue_digest = catalogue.with_suffix(".sha256").read_text().split()[0]
    revision = json.loads((root / "model-revisions.json").read_text())[ACTOR]
    qwen.mkdir()
    save(qwen / "run-config.json", {"slurm_job": os.environ["SLURM_JOB_ID"], "protocol": config,
                                   "revision": revision, "reward_panel_sha256": panel_digest})
    prepare(root, qwen, config, revision, catalogue, catalogue_digest, excluded_groups=excluded, freeze_dev=False)
    current = {row["group"] for row in read_rows(qwen / "sft-train.jsonl")}
    original = {row["group"] for row in read_rows(root / "sft-20261203-a/sft-train.jsonl")}
    if current & excluded:
        raise ValueError("The candidate SFT cohort contains a frozen reward-screen group")
    counts = {"reward_panel_sha256": panel_digest, "expanded_groups": len(current),
              "original_groups_retained": len(current & original), "original_groups_omitted": len(original - current),
              "new_groups": len(current - original)}
    save(qwen / "expanded-input-check.json", counts)
    print(json.dumps(counts), flush=True)
    train(qwen, config, revision)


if __name__ == "__main__":
    main()
