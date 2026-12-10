"""Test whether a larger teacher can explain a failure before choosing where to edit."""

import json
import os
from pathlib import Path

from grader_pilot import ALTERNATE_TEACHER, Generator, context, read_rows, split_thought, write_row
from verify import Verifier
from whole_proof_sft import digest_file, save


def diagnosis_prompt(row):
    return (
        context(row)
        + "\nReview this Lean attempt. Explain the earliest mathematically consequential decision you can support "
        "from the proof and Lean record. Distinguish it from the location of the first diagnostic. If the proof "
        "is unfinished without an identifiable wrong tactic, state the open obligation and one way to test a strategy. "
        "If the proof is accepted, say no correction is needed. Give a brief diagnosis and one concrete check in plain "
        "English. Do not write a replacement proof or invent a Lean result."
    )


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    run = root / "dev-20261203-qwen-diagnosis-only-a"
    config = json.loads((Path(__file__).parent / "protocol.json").read_text())["teacher_diagnosis_only"]
    weight_receipt = json.loads((root / "qwen-teacher-weight-receipt.json").read_text())
    if weight_receipt["model"] != ALTERNATE_TEACHER:
        raise ValueError("The teacher receipt does not match the planned model")
    older = root / "dev-20261203-b/captures.jsonl"
    fresh = root / "dev-20261203-sft-graph-a/captures.jsonl"
    by_id = {row["id"]: row for source in (older, fresh) for row in read_rows(source) if row["id"] in config["ids"]}
    run.mkdir()
    with Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
        clean = {"id": "known-correct", "statement": "(n : ℕ) : n = n", "body": "  rfl",
                 "generation": {"text": ""}, "verdict": verifier.check("(n : ℕ) : n = n", "  rfl")}
    if clean["verdict"]["status"] != "accepted":
        raise ValueError("The accepted proof control did not replay")
    by_id[clean["id"]] = clean
    save(run / "run-config.json", {"protocol": config, "teacher": weight_receipt, "slurm_job": os.environ["SLURM_JOB_ID"],
         "inputs_sha256": {older.parent.name: digest_file(older), fresh.parent.name: digest_file(fresh)}})
    actor = Generator(ALTERNATE_TEACHER, weight_receipt["revision"])
    try:
        for item in config["ids"]:
            row = by_id[item]
            prompt = diagnosis_prompt(row)
            for mode in config["modes"]:
                if mode == "reason_first":
                    limits = {"thinking_tokens_including_closure": config["reasoning_tokens"],
                              "lean_tokens_including_eos": config["answer_tokens"]}
                    result, = actor.generate_whole_proofs([prompt], limits, config["seed"])
                else:
                    result, = actor.generate([prompt], config["answer_tokens"], config["seed"], thinking=False)
                thought, answer = split_thought(result["text"])
                write_row(run / "diagnoses.jsonl", {"id": item, "mode": mode, "generation": result,
                          "diagnosis": answer, "reasoning": thought, "source_lean_status": row["verdict"]["status"],
                          "source_first_error_line": row["verdict"].get("first_error_body_line")})
                print(item, mode, result["new_tokens"], flush=True)
    finally:
        actor.close()


if __name__ == "__main__":
    main()
