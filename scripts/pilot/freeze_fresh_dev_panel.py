"""Select a new B200 development panel without reading protected evaluation data."""

from collections import Counter
import csv
import json
import os
from pathlib import Path
import re

from grader_pilot import stable_problems, stored_body, write_row
import verify
from whole_proof_sft import CONCEPTS, digest_file, frozen_train, save, seed_order


ARTIFACT_ID = re.compile(r"\bc[0-9]+\b")
PILOT_DIRECTORIES = ("dev-", "ouro-dev-", "sft-", "train-")
ARTIFACT_FILES = re.compile(r"(case|panel|manifest|episode|outcome|rollout|capture|sample|evaluation|config)")


def inspected_artifacts(root, metadata):
    yield (root / "dev_panel.json")
    yield (metadata / "protocol.json")
    yield (metadata / "setup_status.json")
    for directory in sorted(root.iterdir()):
        if (not directory.is_dir() or directory.is_symlink() or not directory.name.startswith(PILOT_DIRECTORIES)
                or "protected" in directory.name):
            continue
        for path in sorted([*directory.glob("*.json"), *directory.glob("*.jsonl"),
                            *directory.glob("*/*.json"), *directory.glob("*/*.jsonl")]):
            if path.is_file() and not path.is_symlink() and not path.parent.is_symlink() and ARTIFACT_FILES.search(path.name) and not any(
                part in {"lean", "adapter", "cache"} or "protected" in part for part in path.relative_to(directory).parts
            ):
                yield path


def prior_groups(paths, dev):
    groups = set()
    receipts = []
    for path in paths:
        keys = set()
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                keys.update(item for item in ARTIFACT_ID.findall(line) if item in dev)
        if keys:
            groups.update(dev[item]["group"] for item in keys)
        receipts.append({"path": str(path), "sha256": digest_file(path), "matched_ids": len(keys)})
    return groups, receipts


def select_cases(rows, dev, excluded, config, thresholds, check, output):
    cells = {(concept, band): [] for band in ("long", "short") for concept in CONCEPTS}
    for row in rows:
        raw_length = row["shortest_proof_tokens"]
        tags = {tag.strip() for tag in row["topic_tags"].split("|")}
        concept = next((tag for tag in CONCEPTS if tag in tags), None)
        if not raw_length or concept is None:
            continue
        length = int(raw_length)
        if length >= thresholds["long_min_reference_tokens"]:
            cells[concept, "long"].append(row)
        elif length <= thresholds["short_max_reference_tokens"] or config.get("short_control_fallback"):
            cells[concept, "short"].append(row)
    seen = set(excluded)
    picked = []
    for (concept, band), options in cells.items():
        wanted = config[f"{band}_groups_per_concept"]
        count = 0

        def priority(row):
            length = int(row["shortest_proof_tokens"])
            fallback = band == "short" and length > thresholds["short_max_reference_tokens"]
            return fallback, length if fallback else 0, seed_order(config["selection_seed"], row["id"])

        for row in sorted(options, key=priority):
            item = dev[row["id"]]
            group = item["group"]
            if group in seen:
                continue
            proof, = [retained for retained in item["proofs"] if retained["id"] == row["shortest_proof_id"]]
            verdict = check(item["statement"], stored_body(proof["proof"]))
            write_row(output, {"id": row["id"], "reference_proof_id": proof["id"], "concept": concept, "band": band,
                               "verdict": verdict})
            if verdict["status"] in {"setup_error", "crash"}:
                raise RuntimeError("The pinned Lean verifier failed during panel selection")
            if verdict["status"] != "accepted":
                continue
            picked.append({"id": row["id"], "group": group, "statement": item["statement"], "prefix": "",
                           "concept": concept, "band": band, "reference_proof_id": proof["id"],
                           "reference_tokens": int(row["shortest_proof_tokens"]), "short_cutoff_fallback": priority(row)[0]})
            seen.add(group)
            count += 1
            if count == wanted:
                break
        if count != wanted:
            raise ValueError(f"The fresh DEV cell {concept}, {band} supplied only {count}/{wanted} groups")
    return picked


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    metadata = Path(__file__).parent
    config = json.loads((metadata / "protocol.json").read_text())["fresh_dev_validation"]
    original, dev = stable_problems(root)
    dev_catalogue = root / "graph-v1/dev-catalogue-v4.csv"
    if digest_file(dev_catalogue) != original["source_digests"]["dev.csv"]:
        raise ValueError("DEV catalogue hash differs from the original receipt")
    with dev_catalogue.open(newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != len(dev) or {row["id"] for row in rows} != dev.keys() or any(row["split"] != "dev" for row in rows):
        raise ValueError("DEV catalogue ancestry differs from the V4 split")
    train_catalogue = root / "graph-v1/train-catalogue-v4.csv"
    train, _, train_sha = frozen_train(root, train_catalogue, train_catalogue.with_suffix(".sha256").read_text().split()[0])
    train_groups = {item["group"] for item in train.values()}
    used_groups, receipts = prior_groups(inspected_artifacts(root, metadata), dev)
    out = root / "fresh-heldout-dev-20261204-b"
    out.mkdir()
    save(out / "historical-artifacts.json", receipts)
    verify.HEADER += "set_option autoImplicit false\n"
    with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
        selected = select_cases(rows, dev, used_groups | train_groups, config, original["selection"],
                                verifier.check, out / "reference-checks.jsonl")
    manifest = out / "cases.json"
    save(manifest, {"cases": selected, "protocol": config, "source_digests": original["source_digests"],
                    "train_sha256": train_sha, "historical_artifacts_sha256": digest_file(out / "historical-artifacts.json")})
    summary = {"slurm_job": os.environ["SLURM_JOB_ID"], "groups": len(selected), "excluded_dev_groups": len(used_groups),
               "by_band": Counter(row["band"] for row in selected), "cases_sha256": digest_file(manifest),
               "reference_tokens_by_concept": {concept: {band: [row["reference_tokens"] for row in selected
                    if row["concept"] == concept and row["band"] == band] for band in ("short", "long")} for concept in CONCEPTS},
               "short_cutoff_fallbacks": [row["concept"] for row in selected if row["short_cutoff_fallback"]]}
    save(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
