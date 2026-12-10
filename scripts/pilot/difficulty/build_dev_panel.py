"""Select and validate the EXP-031 development problems for the grader pilot."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


CONCEPTS = ("GCD and coprimality", "Congruences", "Divisibility")
SELECTION_PREFIX = "exp031-prm-dev-v1:"
NEGATIVE_CONTROLS = {
    "c6445": (
        "Analytic contradiction, awaiting Lean control replay. If lcm(a,b)=120, then "
        "25 does not divide a. lcm(a,c)=450 then implies 25 divides c, which "
        "contradicts lcm(b,c)=720. Do not count it as a natural grader failure."
    ),
}
EXAMPLE_NOTES = {
    "c28902": (
        "The stored reference is long by the catalogue proxy. The statement has "
        "a short semantic route through parity of the product; empirical difficulty is pending."
    ),
    "c28719": (
        "Pairwise LCM constraints with an explicit disjunction of triples. The stored "
        "proof length can reflect case enumeration as well as mathematical dependence."
    ),
}


def values(cell):
    return tuple(value.strip() for value in cell.split("|") if value.strip())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def ordered_groups(candidates):
    ranked = sorted(candidates, key=lambda row: (int(row["shortest_proof_tokens"]), row["id"]))
    size = len(ranked) // 3
    return {"short": ranked[:size], "long": ranked[-size:]}


def weave(cells, count):
    return [cells[concept][i] for i in range(count) for concept in CONCEPTS]


def build(release):
    dev_path = release / "data/exp031_splits_v4/dev.jsonl"
    manifest_path = dev_path.with_name("manifest.json")
    catalogue_path = release / "data/exp031_problem_catalogue_v1/dev.csv"
    dev_bytes = dev_path.read_bytes()
    frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256(dev_bytes) != frozen["sha256"]["dev.jsonl"]:
        raise ValueError("DEV input digest differs from the release manifest")
    dev_rows = [json.loads(line) for line in dev_bytes.splitlines()]
    records = {row["id"]: row for row in dev_rows}
    with catalogue_path.open(encoding="utf-8", newline="") as source:
        catalogue = list(csv.DictReader(source))
    catalogue_ids = {row["id"] for row in catalogue}
    if (
        len(records) != len(dev_rows)
        or len(catalogue_ids) != len(catalogue)
        or catalogue_ids != records.keys()
        or len(records) != frozen["counts"]["dev"]
        or any(row["split"] != "dev" for row in catalogue)
    ):
        raise ValueError("DEV catalogue and frozen DEV rows disagree")

    candidates = []
    for row in catalogue:
        tags = values(row["topic_tags"])
        concept = next((topic for topic in CONCEPTS if topic in tags), None)
        if concept is not None and row["shortest_proof_tokens"]:
            candidates.append({**row, "concept": concept})
    groups = ordered_groups(candidates)
    panel = []
    cells = {}
    for band, group in groups.items():
        cells[band] = {}
        for concept in CONCEPTS:
            pool = (row for row in group if row["concept"] == concept)
            chosen = sorted(pool, key=lambda row: sha256((SELECTION_PREFIX + row["id"]).encode()))[:8]
            if len(chosen) != 8:
                raise ValueError(f"DEV cannot fill the {band} / {concept} cell")
            cells[band][concept] = []
            for rank, row in enumerate(chosen, 1):
                record = records[row["id"]]
                if (row["shortest_proof_id"] not in {proof["id"] for proof in record["proofs"]}
                    or int(row["accepted_proofs"]) != len(record["proofs"])
                    or set(values(row["sources"])) != set(record["sources"])):
                    raise ValueError(f"DEV row provenance differs for {row['id']}")
                problem = {
                    "id": row["id"],
                    "split": "dev",
                    "group": record["group"],
                    "merged_ids": record["merged_ids"],
                    "concept": concept,
                    "topic_tags": values(row["topic_tags"]),
                    "topic_basis": values(row["topic_basis"]),
                    "source_datasets": record["sources"],
                    "source_names": values(row["source_names"]),
                    "statement_sha256": sha256(record["statement"].encode()),
                    "reference_proof_id": row["shortest_proof_id"],
                    "reference_proof_tokens": int(row["shortest_proof_tokens"]),
                    "reference_proof_lines": int(row["shortest_proof_lines"]),
                    "reference_length_band": band,
                    "cell_rank": rank,
                    "panel": "reserve",
                    "empirical_qwen_difficulty": None,
                }
                if row["id"] in NEGATIVE_CONTROLS:
                    problem["panel"] = "negative_control"
                    problem["statement_review_note"] = NEGATIVE_CONTROLS[row["id"]]
                elif row["id"] in EXAMPLE_NOTES:
                    problem["statement_review_note"] = EXAMPLE_NOTES[row["id"]]
                panel.append(problem)
                if problem["panel"] != "negative_control":
                    cells[band][concept].append(problem)

    if len({row["group"] for row in panel}) != 48:
        raise ValueError("Development panel contains repeat problem groups")
    long_cases = weave(cells["long"], 4)
    short_cases = weave(cells["short"], 2)
    for role, selected in (("long_candidate", long_cases), ("short_control", short_cases)):
        for rank, problem in enumerate(selected, 1):
            problem.update(panel=role, pilot_order=rank)

    return {
        "schema_version": 1,
        "experiment": "EXP-031",
        "source_commit": "513a0714df616a505b14619fb19e0b4823c40e7e",
        "source_digests": {"dev.jsonl": sha256(dev_bytes), "dev.csv": sha256(catalogue_path.read_bytes())},
        "selection": {
            "population": "Frozen V4 DEV rows with a catalogue concept and reference proof length",
            "concept_priority": CONCEPTS,
            "eligible_problems": len(candidates),
            "reference_length_order": ["shortest_proof_tokens", "id"],
            "reference_length_cut": "First and last floor(n/3) rows in reference-length order",
            "short_max_reference_tokens": int(groups["short"][-1]["shortest_proof_tokens"]),
            "long_min_reference_tokens": int(groups["long"][0]["shortest_proof_tokens"]),
            "cell_selection": "Top eight by SHA-256 of exp031-prm-dev-v1: followed by stable ID",
            "pilot_selection": "Interleave concepts in cell rank order, skipping registered negative controls",
            "label_scope": (
                "Relative length of stored reference proofs under the corpus audit tokenizer. "
                "Topic tags are catalogue suggestions. Neither field measures Qwen difficulty."
            ),
            "observed_qwen_difficulty": "Pending B200 rollout and Lean verification; no Qwen outcomes used for selection.",
        },
        "counts": dict(Counter(row["panel"] for row in panel)),
        "pilot_problem_ids": [row["id"] for row in long_cases],
        "short_control_ids": [row["id"] for row in short_cases],
        "negative_control_ids": [row["id"] for row in panel if row["panel"] == "negative_control"],
        "problems": panel,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="EXP-031 repository containing V4 DEV and its catalogue")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(args.release), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
