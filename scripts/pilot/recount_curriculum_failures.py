"""Audit terminal failure modes and replay exact duplicate headers on B200."""

from collections import Counter
import json
import os
from pathlib import Path

from grader_pilot import read_rows, verified_candidate, write_row
import verify
from whole_proof_sft import digest_file, save
from witness_reasoning_edit import strip_exact_duplicate_header


DIAGNOSTICS = ("PILOT_EXTRA_COMMAND", "unexpected token", "unknown tactic", "unknown identifier", "unknown constant",
               "invalid field", "invalid projection", "type mismatch", "application type mismatch", "unsolved goals")


def failure_kind(row):
    verdict = row["verdict"]
    if verdict["status"] != "rejected":
        return verdict["status"]
    diagnostic = verdict.get("first_error") or ""
    return next((prefix for prefix in DIAGNOSTICS if diagnostic.startswith(prefix)), "other_lean_rejection")


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    source = root / "train-unassisted-curriculum-20261204-d"
    audit, = read_rows(root / "run-2425.curriculum-recount.jsonl")
    baseline = audit["curriculum_reward_screen"]
    case_path = source / "cases.json"
    if digest_file(case_path) != baseline["cases_sha256"]:
        raise ValueError("The frozen curriculum data changed")
    panel = json.loads(case_path.read_text())
    cases = {case["id"]: case for case in panel["cases"]}
    expected = {(item, seed) for item in cases for seed in panel["protocol"]["seeds"]}
    out = root / "curriculum-failure-replay-20261204-a"
    out.mkdir()
    verify.HEADER += "set_option autoImplicit false\n"
    result = {}
    with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
        for model in ("qwen", "ouro"):
            original = source / model / "episodes.jsonl"
            if digest_file(original) != baseline["actors"][model]["episodes_sha256"]:
                raise ValueError("The archived model outputs changed")
            sampled = read_rows(original)
            if len(sampled) != len(expected) or {(r["id"], r["seed"]) for r in sampled} != expected:
                raise ValueError("The audited set differs from the frozen evaluation table")
            mode, normalized, by_class = Counter(), Counter(), {}
            for row in sampled:
                case = cases[row["id"]]
                if row["statement"] != case["statement"]:
                    raise ValueError("A diagnostic does not refer to the original evaluated theorem")
                band = by_class.setdefault(case["band"], Counter())
                kind = failure_kind(row)
                mode[kind] += 1
                band[kind] += 1
                if row["verdict"]["status"] == "accepted":
                    continue
                replay = strip_exact_duplicate_header(row["body"], case["statement"])
                if replay is None:
                    continue
                revised = verified_candidate(verifier, case["statement"], replay)
                normalized[revised["status"]] += 1
                write_row(out / "header-replays.jsonl", {"model": model, "id": row["id"], "seed": row["seed"],
                          "archived": row["verdict"], "verdict": revised})
            result[model] = {"attempts": len(sampled), "archived_diagnostics": mode, "diagnostics_by_solver_class": by_class,
                             "exact_duplicate_header_replays": normalized, "episodes_sha256": digest_file(original)}
    save(out / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
