"""Screen the generated witness separately from full proof acceptance."""

from collections import Counter
import json
import os
from pathlib import Path

from grader_pilot import read_rows
import verify
from whole_proof_sft import digest_file, save
from witness_reasoning_edit import extract_witness, witness_check


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    source = root / "dev-20261203-checked-hint-context-a"
    config = json.loads((source / "run-config.json").read_text())
    case = next(case for case in config["protocol"]["cases"] if case["id"] == "c9177")
    body_path = source / "outcomes.jsonl"
    count_info = read_rows(root / "run-2408.checked-hint-recount.jsonl")
    if len(count_info) != 1 or count_info[0]["checked_hint_context"]["episodes_sha256"] != digest_file(body_path):
        raise ValueError("The original matched hint outcomes differ from their recount")
    arms = ("scratch_neutral", "scratch_checked", "failed_neutral", "failed_checked")
    expected = {(arm, seed) for arm in arms for seed in config["protocol"]["seeds"]}
    samples = [row for row in read_rows(body_path) if row["id"] == case["id"]]
    if len(samples) != len(expected) or {(r["arm"], r["generation"]["seed"]) for r in samples} != expected:
        raise ValueError("The screened hint witness episodes are incomplete")
    archived = root / case["source"]
    if digest_file(archived) != config["sources_sha256"][case["source"]]:
        raise ValueError("The original wrong witness trace changed")
    original, = [row for row in read_rows(archived) if row["id"] == case["id"]]
    wrong = extract_witness(original["body"])
    if wrong is None or wrong != extract_witness(case["known_decision"]):
        raise ValueError("The original failure no longer binds to the stated first witness")

    job_id = os.environ["SLURM_JOB_ID"]
    out = root / f"checked-hint-witness-{job_id}"
    out.mkdir()
    verify.HEADER += "set_option autoImplicit false\n"
    grouped = {arm: Counter() for arm in arms}
    with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier, (out / "rows.jsonl").open("x") as file:
        control = {"known_wrong": witness_check(verifier, wrong)["status"],
                   "known_necessary_values": witness_check(verifier, "(2 * k^2 - k) / 2")["status"]}
        if control != {"known_wrong": "rejected", "known_necessary_values": "accepted"}:
            raise ValueError("The pointwise witness screen failed its known controls")
        for sample in samples:
            witness = extract_witness(sample["body"])
            check = witness_check(verifier, witness)
            arm = sample["arm"]
            grouped[arm][check["status"]] += 1
            grouped[arm]["exact_original_witness"] += witness == wrong
            grouped[arm]["full_proof_accepted"] += sample["verdict"]["status"] == "accepted"
            row = {"arm": arm, "seed": sample["generation"]["seed"], "witness": witness, "witness_check": check,
                   "full_verdict": sample["verdict"]["status"]}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = {"case": case["id"], "retrospective": True, "witness_controls": control, "attempts_by_arm": grouped,
              "conditions_k": [2, 4], "source_sha256": digest_file(body_path)}
    save(out / "summary.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
