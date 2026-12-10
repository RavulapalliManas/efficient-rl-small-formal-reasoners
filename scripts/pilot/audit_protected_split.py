"""Check release membership on B200 and emit aggregate metadata only."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re


IDENTIFIER = r"[^\W\d][\w'₀-₉]*"
LEAN_TOKEN = re.compile(rf"{IDENTIFIER}(?:\.{IDENTIFIER})*|\d[\d_]*|:=|=>|->|<=|>=|!=|\S")
BINDER_END = {"(": ")", "{": "}", "[": "]", "⦃": "⦄"}
NESTED_SCOPE = {"∀", "∃", "∃!", "fun", "forall", "exists", "let", "match", "where", "by", "Σ", "λ"}


def outer_binder_key(statement):
    """Conservatively match explicitly named outer Lean binders, preserving constants and the goal."""
    if any(marker in statement for marker in ('"', "«", "`", "/-", "--", "#")):
        return None
    tokens = LEAN_TOKEN.findall(statement)
    if tokens[:1] in (["theorem"], ["lemma"]):
        if len(tokens) < 3 or not re.fullmatch(IDENTIFIER, tokens[1]):
            return None
        tokens = tokens[2:]
    if tokens[-2:] == [":=", "by"]:
        tokens = tokens[:-2]
    if any(token in NESTED_SCOPE or token == ":=" for token in tokens):
        return None

    names, canonical = {}, []
    start = 0
    while start < len(tokens) and tokens[start] in BINDER_END:
        close = BINDER_END[tokens[start]]
        stack, colon = [close], None
        end = start + 1
        while end < len(tokens) and stack:
            word = tokens[end]
            if word == ":" and len(stack) == 1 and colon is None:
                colon = end
            if word in BINDER_END:
                stack.append(BINDER_END[word])
            elif word in BINDER_END.values():
                if word != stack.pop():
                    return None
            end += 1
        if stack or colon is None or colon == end - 2:
            return None
        declared = tokens[start + 1:colon]
        if not declared or any(not re.fullmatch(IDENTIFIER, name) or name == "_" or name in names for name in declared):
            return None
        if len(set(declared)) != len(declared):
            return None
        annotation = [names.get(token, token) for token in tokens[colon + 1:end - 1]]
        for name in declared:
            names[name] = f"#binder{len(names)}"
            canonical.extend([tokens[start], names[name], ":", *annotation, close])
        start = end
    if not names or tokens[start:start + 1] != [":"] or start + 1 == len(tokens):
        return None
    canonical.extend(names.get(token, token) for token in tokens[start:])
    return hashlib.sha256(json.dumps(canonical, ensure_ascii=False).encode()).hexdigest()


def binder_index(path, expected):
    keys = defaultdict(set)
    digest = hashlib.sha256()
    counts = Counter()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            counts["records"] += 1
            key = outer_binder_key(row["statement"])
            if key is not None:
                keys[key].add(row["id"])
                counts["covered"] += 1
    if digest.hexdigest() != expected:
        raise ValueError(f"Release digest differs for {path.name}")
    return keys, counts


def audit_outer_binders(job_id, split, manifest, protected_manifest, expected_protected):
    if hashlib.sha256(protected_manifest.read_bytes()).hexdigest() != expected_protected:
        raise ValueError("The protected cohort changed after the eligibility audit")
    pool = read_verified_rows(split / "test_pool.jsonl", manifest["sha256"]["test_pool.jsonl"])
    eligible = read_verified_rows(protected_manifest, expected_protected)
    train, train_counts = binder_index(split / "train.jsonl.gz", manifest["sha256"]["train.jsonl"])
    dev, dev_counts = binder_index(split / "dev.jsonl", manifest["sha256"]["dev.jsonl"])
    keys = defaultdict(list)
    covered = 0
    for item, chosen in eligible.items():
        versions = [v for v in pool[item]["versions"] if v["rid"] == chosen["version_rid"]
                    and statement_digest(v["statement"]) == chosen["statement_sha256"]]
        if len(versions) != 1:
            raise ValueError("A protected formalization differs from the eligible, frozen version")
        key = outer_binder_key(versions[0]["statement"])
        if key is not None:
            covered += 1
            keys[key].append(item)

    candidates = []
    flagged = Counter()
    for key, ids in sorted(keys.items()):
        if key in train or key in dev or len(ids) > 1:
            candidates.append({"syntax_key": key, "candidate_ids": sorted(ids),
                               "train_ids": sorted(train.get(key, ())), "dev_ids": sorted(dev.get(key, ()))})
            flagged["across_train"] += len(ids) if key in train else 0
            flagged["across_dev"] += len(ids) if key in dev else 0
            flagged["within_protected"] += len(ids) if len(ids) > 1 else 0
    report = {"train": train_counts, "dev": dev_counts, "protected_records": len(eligible), "protected_covered": covered,
              "candidate_matches": flagged, "review_clusters": len(candidates), "protected_sha256": expected_protected,
              "proofs_scored": 0}
    path = Path(f"run-{job_id}.protected-binder-review.jsonl")
    with path.open("x") as store:
        for row in candidates:
            store.write(json.dumps(row, sort_keys=True) + "\n")
    report["review_clusters_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(report, sort_keys=True), flush=True)


def record_fields(value, path=(), depth=0):
    if isinstance(value, dict) and depth < 4:
        for key, nested in value.items():
            if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,40}", key):
                field = (*path, key)
                yield field, nested
                yield from record_fields(nested, field, depth + 1)
    elif isinstance(value, list) and depth < 4:
        for nested in value:
            yield from record_fields(nested, (*path, "[]"), depth + 1)


def indices(path):
    digest = hashlib.sha256()
    ids, groups, statements = set(), set(), set()
    schema = set()
    statement_rows = group_rows = 0
    records = 0
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            records += 1
            if item := row.get("id", row.get("problem_id")):
                ids.add(item)
            row_groups, row_statements = set(), set()
            for field, value in record_fields(row):
                schema.add(".".join(field))
                if not isinstance(value, str) or not value.strip():
                    continue
                if field[-1] in ("group", "problem_group", "group_id", "dedup_group"):
                    row_groups.add(value)
                if field[-1] in ("statement", "lean_statement", "formal_statement"):
                    text = " ".join(value.split())
                    row_statements.add(hashlib.sha256(text.encode()).hexdigest())
            groups.update(row_groups)
            statements.update(row_statements)
            group_rows += bool(row_groups)
            statement_rows += bool(row_statements)
    return {"sha256": digest.hexdigest(), "records": records, "ids": ids, "groups": groups, "statements": statements,
            "rows_with_groups": group_rows, "rows_with_statements": statement_rows, "field_names": sorted(schema)}


def provenance(data, expected):
    return {"sha256": data["sha256"], "digest_matches": data["sha256"] == expected,
            "records": data["records"], "rows_with_groups": data["rows_with_groups"],
            "rows_with_statements": data["rows_with_statements"],
            **{f"distinct_{key}": len(data[key]) for key in ("ids", "groups", "statements")}}


def overlaps(left, right):
    return {key: len(left[key] & right[key]) if left[key] and right[key] else None
            for key in ("ids", "groups", "statements")}


def statement_digest(value):
    return hashlib.sha256(" ".join(value.split()).encode()).hexdigest()


def read_verified_rows(path, expected):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"Protected release digest differs for {path.name}")
    rows = [json.loads(line) for line in contents.splitlines()]
    index = {row["id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate protected release ID in {path.name}")
    return index


def keyword_recount(summary):
    positives = summary["labeled_number_theory"]
    matches = summary["keyword_matches_labeled"]
    p, r = summary["keyword_precision"], summary["keyword_recall"]
    consistent = [n for n in range(min(positives, matches) + 1) if round(n / matches, 4) == p and round(n / positives, 4) == r]
    if len(consistent) != 1:
        raise ValueError("The rounded keyword metrics do not uniquely determine the published comparison")
    matched, = consistent
    return {"keyword_matches_with_number_theory_label": matched, "keyword_matches_without_number_theory_label": matches - matched,
            "number_theory_labels_missed_by_keywords": positives - matched,
            "neither_keyword_match_nor_number_theory_label": summary["labeled"] - positives - matches + matched}


def audit_label_provenance(root, testsets, summary):
    checked = root / "protected-defeq-2409"
    overlap = json.loads((checked / "summary.json").read_text())
    names = ("test_number_theory.jsonl", "test_general.jsonl", "human_check.jsonl")
    audits = {}
    artifacts = {}
    for name in names:
        data = (testsets / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != summary["sha256"][name]:
            raise ValueError(f"The V2 export changed at {name}")
        audits[name] = digest
        artifacts[name] = [json.loads(line) for line in data.splitlines()]
    labels = {row["id"]: row for row in artifacts[names[0]]}
    if len(labels) != len(artifacts[names[0]]) or len(labels) != summary["number_theory"]:
        raise ValueError("Number-theory export membership differs from the release summary")
    reasons = Counter(row.get("reason") for row in labels.values())
    if dict(reasons) != summary["number_theory_by_reason"]:
        raise ValueError("Number-theory export provenance differs from the published counts")
    retained = read_verified_rows(checked / "candidates_after_confirmed_type_exclusions.jsonl", overlap["filtered_candidates_sha256"])
    if len(retained) != overlap["remaining_candidates"] or not retained.keys() <= labels.keys():
        raise ValueError("The provisional cohort changed after the type-overlap audit")
    levels = Counter()
    retained_reasons = Counter()
    for item, selection in retained.items():
        row = labels[item]
        if (row.get("number_theory") is not True or row.get("label_conflict") is not False
                or row.get("level_conflict") is not False or row.get("level") != selection["level"]):
            raise ValueError("A retained topic or level label is inconsistent with the frozen manifest")
        levels[row["level"]] += 1
        retained_reasons[row.get("reason")] += 1
    review_rows = artifacts[names[2]]
    if len(review_rows) != sum(summary["by_level"]["human_check"].values()):
        raise ValueError("The human-check metadata file differs from the announced sample")
    review_fields = Counter(key for row in review_rows for key in row if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,40}", key))
    general = artifacts[names[1]]
    if len(general) != summary["general"]:
        raise ValueError("The general export disagrees with its recorded row count")
    general_labels = Counter("missing" if "number_theory" not in row else str(row["number_theory"]) for row in general)
    return {"recorded_gate_passed": summary["gate_passed"], "keyword_vs_existing_labels": keyword_recount(summary),
            "number_theory_export_reasons": reasons, "retained_candidate_reasons": retained_reasons,
            "retained_levels": levels, "retained_sha256": overlap["filtered_candidates_sha256"],
            "general_recorded_number_theory": summary["general_number_theory"], "general_export_flags": general_labels,
            "human_check_number_of_rows": len(review_rows), "human_check_schema_counts": review_fields,
            "verified_v2_sha256": audits, "proofs_scored": 0}


def eligible_version(label, candidate, existing_ids, existing_statements):
    if label.get("reason") != "label" or label.get("number_theory") is not True:
        return None, "not_explicit_number_theory_label"
    if label.get("label_conflict") is not False or label.get("level_conflict") is not False:
        return None, "conflicted_or_unverified_metadata"
    if candidate["id"] in existing_ids or any(statement_digest(v["statement"]) in existing_statements
                                             for v in candidate["versions"] if isinstance(v.get("statement"), str)):
        return None, "overlap_with_train_or_dev"
    if candidate.get("elaborates") is not True or candidate.get("flagged") is not False or candidate.get("trivial") is not False:
        return None, "group_did_not_pass_formal_checks"
    checked = [v for v in candidate["versions"] if v.get("elaborates") is True and v.get("trivial") is False
               and v.get("vacuous") is False and v.get("negation_proved") is False
               and isinstance(v.get("statement"), str) and v["statement"].strip() and v.get("rid")]
    if not checked:
        return None, "no_eligible_formalization"
    version = min(checked, key=lambda v: (str(v["rid"]), statement_digest(v["statement"])))
    return {"id": candidate["id"], "version_rid": version["rid"], "level": label.get("level"),
            "statement_sha256": statement_digest(version["statement"])}, "eligible"


def protected_panel(job_id, split, testsets, manifest, export_summary, train, dev):
    for name, rows in (("train.jsonl", train), ("dev.jsonl", dev)):
        if rows["sha256"] != manifest["sha256"][name]:
            raise ValueError(f"Release digest differs for {name}")
    labeled_name = "test_number_theory.jsonl"
    labels = read_verified_rows(testsets / labeled_name, export_summary["sha256"][labeled_name])
    pool = read_verified_rows(split / "test_pool.jsonl", manifest["sha256"]["test_pool.jsonl"])
    reasons = Counter(row.get("reason") for row in labels.values())
    if reasons != export_summary["number_theory_by_reason"] or len(labels) != export_summary["number_theory"]:
        raise ValueError("V2 number-theory row provenance differs from its release summary")
    if not labels.keys() <= pool.keys():
        raise ValueError("V2 contains IDs absent from the V4 candidate release")
    existing_ids = train["ids"] | dev["ids"]
    existing_statements = train["statements"] | dev["statements"]
    quarantine, eligible = Counter(), []
    seen = set()
    for item in sorted(labels):
        kept, reason = eligible_version(labels[item], pool[item], existing_ids, existing_statements)
        if kept is None:
            quarantine[reason] += 1
            continue
        if kept["statement_sha256"] in seen:
            quarantine["duplicate_candidate_statement"] += 1
            continue
        seen.add(kept["statement_sha256"])
        eligible.append(kept)
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in eligible).encode()
    panel = Path(f"run-{job_id}.protected-number-theory-candidates.jsonl")
    with panel.open("xb") as file:
        file.write(data)
    results = {"slurm_job": job_id, "v2_recorded_label_gate": export_summary["gate_passed"],
               "label_provenance": dict(reasons), "label_conflict_field_types": dict(Counter(type(row.get("label_conflict")).__name__ for row in labels.values())),
               "candidate_groups": len(labels), "eligible_groups": len(eligible), "quarantined_by_reason": dict(quarantine),
               "eligible_by_level": dict(Counter(str(row["level"]) for row in eligible)),
               "v4_recorded_exclusions": manifest["summary"]["exclusion"], "candidate_manifest_sha256": hashlib.sha256(data).hexdigest(),
               "candidate_manifest": str(panel), "proofs_scored": 0}
    with Path(f"run-{job_id}.protected-number-theory-audit.json").open("x") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eligible-cohort", action="store_true")
    mode.add_argument("--outer-binder-overlap", action="store_true")
    mode.add_argument("--label-provenance", action="store_true")
    args = parser.parse_args()
    job_id = os.environ["SLURM_JOB_ID"]
    releases = Path.cwd().parent / "exp031"
    split = releases / "exp031_splits_v4"
    manifest = json.loads((split / "manifest.json").read_text())
    if args.outer_binder_overlap:
        source = json.loads(Path("run-2391.protected-number-theory-audit.json").read_text())
        audit_outer_binders(job_id, split, manifest, Path(source["candidate_manifest"]), source["candidate_manifest_sha256"])
        return
    testsets = releases / "exp031_testsets_v2"
    export_summary = json.loads((testsets / "summary.json").read_text())
    if args.label_provenance:
        result = audit_label_provenance(Path.cwd(), testsets, export_summary)
        with Path(f"run-{job_id}.label-provenance.json").open("x") as output:
            json.dump(result, output, sort_keys=True, indent=2)
            output.write("\n")
        print(json.dumps(result, sort_keys=True), flush=True)
        return
    train = indices(split / "train.jsonl.gz")
    dev = indices(split / "dev.jsonl")
    if args.eligible_cohort:
        protected_panel(job_id, split, testsets, manifest, export_summary, train, dev)
        return
    pool = indices(split / "test_pool.jsonl")
    results = {"slurm_job": job_id, "v2_release_gate_passed": export_summary["gate_passed"],
               "v4_declared_rows": {key: manifest["counts"][key] for key in ("train", "dev", "test_pool_problems")},
               "train": provenance(train, manifest["sha256"]["train.jsonl"]),
               "dev": provenance(dev, manifest["sha256"]["dev.jsonl"]),
               "candidate_test": provenance(pool, manifest["sha256"]["test_pool.jsonl"]),
               "candidate_test_field_names": pool["field_names"],
               "candidate_by_train": overlaps(pool, train), "candidate_by_dev": overlaps(pool, dev),
               "test_exports": {}}
    for name in ("test_number_theory.jsonl", "test_general.jsonl"):
        export = indices(testsets / name)
        results["test_exports"][name] = {**provenance(export, export_summary["sha256"][name]),
                                         "field_names": export["field_names"],
                                         "by_train": overlaps(export, train), "by_dev": overlaps(export, dev),
                                         "candidate_test_matches": overlaps(export, pool)}
    with Path(f"run-{job_id}.protected-split-audit.json").open("x") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
