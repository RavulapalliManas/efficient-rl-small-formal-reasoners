#!/usr/bin/env python3
"""Recalculate the reported proof scores from the saved attempts. No GPU or Lean needed."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_attempts(path, expected):
    by_problem = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            problem, slot, accepted = row["problem_id"], row["slot"], row["accepted"]
            slots = by_problem.setdefault(problem, {})
            if problem not in expected or slot in slots or not isinstance(accepted, bool):
                raise ValueError(f"{path}: unexpected problem, slot, or outcome for {problem}")
            slots[slot] = accepted
    if any(set(slots) != {1, 2, 3, 4} for slots in by_problem.values()):
        raise ValueError(f"{path}: every scorable problem should have slots 1 to 4")
    return by_problem


def check_score(label, attempts, listed_ids, reported):
    n = len(attempts)
    first = sorted(problem for problem, slots in attempts.items() if slots[1])
    four = sorted(problem for problem, slots in attempts.items() if any(slots.values()))
    counts_match = (n == reported["eligible"]
                    and first == reported["solved_at_1"] and four == reported["solved_at_4"])
    if not counts_match or len(listed_ids) != reported.get("published", len(listed_ids)):
        raise ValueError(f"{label}: attempts and published summary disagree")
    print(f"{label:34} {n:5}/{len(listed_ids):<5}  "
          f"{len(first):3}/{n:<5} ({len(first)/n:6.2%})  {len(four):3}/{n:<5} ({len(four)/n:6.2%})")


def main():
    exp2, exp3 = ROOT / "exp2", ROOT / "exp3"
    fixed_dev = read_json(exp2 / "dev-comparison/panel.json")
    new_dev = read_json(exp3 / "run-2313/dev/panel.json")
    # Exp 3 records its smaller GPU generation batch as an extra field.
    if {k: v for k, v in new_dev.items() if k != "generation_batch_size"} != fixed_dev:
        raise ValueError("Exp 2 and Exp 3 DEV panels or declared budgets disagree")
    dev_ids = {row["problem_id"] for row in fixed_dev["rows"]}
    print(f"{'Evaluation':34} {'Scored/listed':13} {'Pass@1':23} Pass@4")
    for name, summary, base, trained in (
        ("Exp 2 DEV", exp2 / "full-train/student/dev-100/summary.json",
         exp2 / "dev-comparison/base.jsonl", exp2 / "full-train/student/dev-100/trained.jsonl"),
        ("Exp 3 DEV", exp3 / "run-2313/dev/summary.json",
         exp3 / "run-2313/dev/base.jsonl", exp3 / "run-2313/dev/trained.jsonl"),
    ):
        scores = read_json(summary)["scores"]
        for arm, path in (("base", base), ("trained", trained)):
            check_score(f"{name} {arm}", read_attempts(path, dev_ids), dev_ids, scores[arm])

    original, retry = exp2 / "protected-test-2303", exp2 / "protected-test-setup-2306"
    panel = {row["problem_id"]: row for row in read_json(original / "panel.json")["rows"]}
    retry_panel = {row["problem_id"]: row for row in read_json(retry / "panel.json")["rows"]}
    old_attempts = read_attempts(original / "trained.jsonl", panel)
    new_attempts = read_attempts(retry / "trained.jsonl", retry_panel)
    report = read_json(retry / "summary.json")
    if (old_attempts.keys() & retry_panel.keys()
            or retry_panel.keys() | report["not_retried"].keys() != panel.keys() - old_attempts.keys()
            or retry_panel.keys() & report["not_retried"].keys()):
        raise ValueError("Exp 2 TEST coverage partitions disagree")
    for problem, row in retry_panel.items():
        if any(row[k] != panel[problem][k] for k in ("statement", "statement_id", "sets")):
            raise ValueError(f"Exp 2 TEST changed the statement or sets for {problem}")

    check_score("Exp 2 TEST original", old_attempts, panel, read_json(original / "summary.json")["scores"]["unique_union"])
    check_score("Exp 2 TEST retry", new_attempts, retry_panel, report["scores"]["unique_union"])
    combined = old_attempts | new_attempts
    for key, label in (("general", "general"), ("number_theory", "number theory"), ("unique_union", "combined")):
        scope = {k for k, row in panel.items() if key == "unique_union" or key in row["sets"]}
        attempts = {k: combined[k] for k in scope & combined.keys()}
        check_score(f"Exp 2 TEST {label}", attempts, scope, report["scores_with_original"][key])


if __name__ == "__main__":
    main()
