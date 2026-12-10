"""Check the elaborated types of the protected split's flagged overlap pairs."""

from collections import Counter
from itertools import combinations, product
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess

from audit_protected_split import outer_binder_key, read_verified_rows, statement_digest
import verify


COMPARE = """run_cmd do
  Lean.Elab.Command.liftTermElabM do
    let a ← Lean.getConstInfo `RlSplitOverlapA
    let b ← Lean.getConstInfo `RlSplitOverlapB
    if a.levelParams != b.levelParams then
      Lean.logInfo "RL_SPLIT_LEVELS_DIFFER"
    else if ← Lean.Meta.isDefEq a.type b.type then
      Lean.logInfo "RL_SPLIT_SAME_TYPE"
    else
      Lean.logInfo "RL_SPLIT_DIFFERENT_TYPE"
"""
MARKERS = {"RL_SPLIT_SAME_TYPE": "same_type", "RL_SPLIT_DIFFERENT_TYPE": "different_type",
           "RL_SPLIT_LEVELS_DIFFER": "unresolved_universe_parameters"}


def declaration(name, statement):
    if outer_binder_key(statement) is None or verify.FORBIDDEN.search(verify.lean_code(statement)):
        raise ValueError("unsupported statement syntax")
    header, _ = verify.declaration(statement, "")
    header = header.removeprefix(f"theorem {verify.TARGET} ").removesuffix(" := by\n")
    return f"axiom {name} {header}\n"


def compare_types(verifier, left, right):
    try:
        a = declaration("RlSplitOverlapA", left)
        b = declaration("RlSplitOverlapB", right)
    except ValueError:
        return "unsupported_syntax"
    try:
        for command in (a, b):
            messages, code = verifier._run(verify.one_command_check(command))
            if code != 0 or any(m.get("severity") == "error" for m in messages):
                return "unsupported_declaration"
        messages, code = verifier._run(a + b + COMPARE)
    except (verify.LeanSetupError, TimeoutError, subprocess.TimeoutExpired, EOFError, OSError, ValueError):
        verifier.close()
        return "unresolved_runtime"
    if code != 0 or any(m.get("severity") == "error" for m in messages):
        return "unresolved_elaboration"
    flags = [MARKERS[m["data"].strip()] for m in messages
             if m.get("severity") in {"info", "information"} and m.get("data", "").strip() in MARKERS]
    return flags[0] if len(flags) == 1 else "unresolved_missing_marker"


def selected_statements(path, expected_sha256, wanted):
    result = {}
    digest = hashlib.sha256()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            if row["id"] in wanted:
                if row["id"] in result:
                    raise ValueError("Duplicate selected statement ID")
                result[row["id"]] = row["statement"]
    if digest.hexdigest() != expected_sha256 or result.keys() != wanted:
        raise ValueError("The reference split differs from the flagged source")
    return result


def duplicate_exclusions(training_overlap, protected_pairs):
    remaining = {item for pair in protected_pairs for item in pair}
    excluded = {item: "confirmed_train_or_dev_equivalence" for item in training_overlap}
    while remaining:
        group = {min(remaining)}
        frontier = set(group)
        while frontier:
            found = {right if left in frontier else left for left, right in protected_pairs
                     if left in frontier or right in frontier}
            frontier = found - group
            group.update(frontier)
        if group & training_overlap:
            for item in group - training_overlap:
                excluded[item] = "protected_equivalent_to_train_or_dev_match"
        else:
            for item in group - {min(group)}:
                excluded[item] = "confirmed_within_protected_equivalence"
        remaining.difference_update(group)
    return excluded


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run the protected audit inside B200 Slurm")
    root = Path.cwd()
    split = root.parent / "exp031" / "exp031_splits_v4"
    manifest = json.loads((split / "manifest.json").read_text())
    scanned = [json.loads(line) for line in (root / "run-2407.out").read_text().splitlines() if line.startswith("{")]
    scan, = scanned
    eligibility = json.loads((root / "run-2391.protected-number-theory-audit.json").read_text())
    clusters_path = root / "run-2407.protected-binder-review.jsonl"
    clusters_bytes = clusters_path.read_bytes()
    if (hashlib.sha256(clusters_bytes).hexdigest() != scan["review_clusters_sha256"]
            or eligibility["candidate_manifest_sha256"] != scan["protected_sha256"]):
        raise ValueError("The protected release or flagged cluster inputs changed")
    clusters = [json.loads(line) for line in clusters_bytes.splitlines()]
    if len(clusters) != scan["review_clusters"] or len({r["syntax_key"] for r in clusters}) != len(clusters):
        raise ValueError("The lexical review clusters differ from their original receipt")
    sources = {"train": ("train.jsonl.gz", "train.jsonl"), "dev": ("dev.jsonl", "dev.jsonl")}
    formal = {label: selected_statements(split / file, manifest["sha256"][digest_key],
              {item for row in clusters for item in row[f"{label}_ids"]}) for label, (file, digest_key) in sources.items()}
    protected = read_verified_rows(root / eligibility["candidate_manifest"], scan["protected_sha256"])
    pool = read_verified_rows(split / "test_pool.jsonl", manifest["sha256"]["test_pool.jsonl"])
    formal["protected"] = {}
    for item in {item for row in clusters for item in row["candidate_ids"]}:
        selected = protected[item]
        versions = [v["statement"] for v in pool[item]["versions"] if v["rid"] == selected["version_rid"]
                    and statement_digest(v["statement"]) == selected["statement_sha256"]]
        formal["protected"][item], = versions

    job_id = os.environ["SLURM_JOB_ID"]
    output = root / f"protected-defeq-{job_id}"
    output.mkdir()
    counts = {label: Counter() for label in ("train", "dev", "protected")}
    quarantined = set()
    within = set()
    verify.HEADER += "set_option autoImplicit false\n"
    with verify.Verifier(root / "cache/lean-runtime", output / "lean") as verifier:
        controls = (
            ("(n m : ℕ) : n ≤ m", "(a : ℕ) (b : ℕ) : a ≤ b", "same_type"),
            ("(n : ℕ) : n < 2", "(m : ℕ) : m < 3", "different_type"),
        )
        actual = [compare_types(verifier, left, right) for left, right, _ in controls]
        if actual != [expected for _, _, expected in controls]:
            raise ValueError(f"The pinned Lean type comparison failed its two known answers: {actual}")
        with (output / "pair-review.jsonl").open("x") as file:
            for row in clusters:
                candidates = row["candidate_ids"]
                for label in counts:
                    pairs = (combinations(candidates, 2) if label == "protected"
                             else product(candidates, row[f"{label}_ids"]))
                    for left, right in pairs:
                        a, b = formal["protected"][left], formal[label][right]
                        if outer_binder_key(a) != row["syntax_key"] or outer_binder_key(b) != row["syntax_key"]:
                            raise ValueError("An audited theorem disagrees with its lexical cluster")
                        verdict = compare_types(verifier, a, b)
                        counts[label][verdict] += 1
                        if verdict == "same_type":
                            if label == "protected":
                                within.add(tuple(sorted((left, right))))
                            else:
                                quarantined.add(left)
                        file.write(json.dumps({"protected_id": left, "comparison_id": right,
                                               "comparison_split": label, "verdict": verdict}, sort_keys=True) + "\n")
    exclusions = duplicate_exclusions(quarantined, within)
    candidate_manifest = output / "candidates_after_confirmed_type_exclusions.jsonl"
    with candidate_manifest.open("x") as file:
        for item, row in protected.items():
            if item not in exclusions:
                file.write(json.dumps(row, sort_keys=True) + "\n")
    with (output / "confirmed_type_exclusions.jsonl").open("x") as file:
        for item, reason in sorted(exclusions.items()):
            file.write(json.dumps({"id": item, "reason": reason}, sort_keys=True) + "\n")
    report = {"clusters": len(clusters), "pair_verdicts": counts, "across_split_protected_same_type": len(quarantined),
              "within_protected_same_type_pairs": len(within), "models_run": 0, "benchmark_proofs_scored": 0,
              "source_clusters_sha256": scan["review_clusters_sha256"],
              "source_candidate_sha256": scan["protected_sha256"], "remaining_candidates": len(protected) - len(exclusions),
              "exclusions": Counter(exclusions.values()),
              "filtered_candidates_sha256": hashlib.sha256(candidate_manifest.read_bytes()).hexdigest(),
              "pair_review_sha256": hashlib.sha256((output / "pair-review.jsonl").read_bytes()).hexdigest()}
    (output / "summary.json").write_text(json.dumps(report, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
