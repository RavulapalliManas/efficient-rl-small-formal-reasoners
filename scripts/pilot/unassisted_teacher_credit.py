"""Recount the available alternate-prover credit on real whole-proof attempts."""

from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoTokenizer

from collect_progress import complete_body
from grader_pilot import ACTOR, TEACHER, Generator, read_rows, write_row
from ouro_dev import checkpoint
from student_policy_rl import MeasuredProgress, leave_one_out, step_rewards
import verify
from whole_proof_sft import digest_file, save


def policy_cases(path, panel, audit):
    data = path / "episodes.jsonl"
    receipt = json.loads((path / "run-config.json").read_text())
    if (receipt["cases_sha256"] != digest_file(panel) or digest_file(data) != audit["episodes_sha256"]):
        raise ValueError("The archived policy episodes changed after paired SFT recount")
    frozen = json.loads(panel.read_text())
    expected = {(case["id"], seed): case for case in frozen["cases"] for seed in frozen["protocol"]["seeds"]}
    episodes = read_rows(data)
    actual = {(row["id"], row["seed"]): row for row in episodes}
    if len(episodes) != len(actual) or actual.keys() != expected.keys():
        raise ValueError("Missing or duplicated whole-proof attempts")
    for pair, row in actual.items():
        case = expected[pair]
        if (row["statement"], row["group"]) != (case["statement"], case["group"]) or row["verdict"]["status"] != "rejected":
            raise ValueError("The current source differs from the fixed zero-acceptance panel")
    return receipt, episodes


def measure(tokenizer, teacher, verifier, episodes, output, policy_config, config):
    actor = SimpleNamespace(tokenizer=tokenizer)
    rollouts = output / "value-rollouts.jsonl"
    rollouts.touch(exist_ok=False)
    head = MeasuredProgress(teacher, config, rollouts, student_tokenizer=tokenizer)
    totals = Counter()
    for item in dict.fromkeys(row["id"] for row in episodes):
        samples = [row for row in episodes if row["id"] == item]
        values = step_rewards(samples, "teacher_progress", actor, verifier, head, policy_config)
        by_index = {i: part["score"] for i, part in enumerate(values) if part["tokens"]}
        centered = dict(zip(by_index, leave_one_out(list(by_index.values())), strict=True)) if len(by_index) > 1 else {}
        local = {}
        for i, (sample, part) in enumerate(zip(samples, values, strict=True)):
            if "choice" in part:
                code = complete_body("</think>" + part["choice"]["text"])
                local[i] = verifier.state(sample["statement"], code)["status"]
            write_row(output / "branches.jsonl", {"id": item, "group": sample["group"], "seed": sample["seed"],
                      "process": part, "lean_local": local.get(i), "advantage": centered.get(i, 0.0)})
        differing = len(set(by_index.values())) > 1
        open_values = {score for i, score in by_index.items() if local[i] == "state"}
        result = {"id": item, "recovered_decisions": len(local), "valued_decisions": len(by_index),
                  "distinct_values": len(set(by_index.values())), "open_states": sum(state == "state" for state in local.values()),
                  "contrast": differing, "contrast_on_open_states": len(open_values) > 1}
        totals["groups"] += 1
        totals["recovered_decisions"] += len(local)
        totals["valued_decisions"] += len(by_index)
        totals["contrasting_groups"] += differing
        totals["contrasting_open_groups"] += result["contrast_on_open_states"]
        write_row(output / "groups.jsonl", result)
        print(json.dumps({"model": output.name, **result}), flush=True)
    return {**totals, "samples": len(episodes), "teacher_continuations": head.rollouts, "teacher_seconds": head.generation_seconds}


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    out = root / "train-unassisted-teacher-credit-20261203-a"
    training = root / "train-unassisted-reward-check-expanded-20261203-a"
    panel = training / "cases.json"
    recount = root / "run-2406.out"
    audit_lines = [json.loads(line) for line in recount.read_text().splitlines() if line.startswith("{")]
    if len(audit_lines) != 1 or audit_lines[0]["paired_sft_coverage"]["shared_cases_sha256"] != digest_file(panel):
        raise ValueError("The whole-proof panel lacks its matched SFT audit")
    prior = audit_lines[0]["paired_sft_coverage"]["results"]
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["unassisted_teacher_credit"]
    versions = json.loads((root / "model-revisions.json").read_text())
    teacher_revision = versions[TEACHER]
    out.mkdir()
    save(out / "run-config.json", {"job": os.environ["SLURM_JOB_ID"], "teacher_revision": teacher_revision,
                                   "paired_source_sha256": digest_file(recount), "protocol": config,
                                   "value_clip": protocol["student_policy_rl"]["value_clip"], "data": prior})
    teacher = Generator(TEACHER, teacher_revision)
    verify.HEADER += "set_option autoImplicit false\n"
    result = {}
    try:
        with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
            for model in ("qwen", "ouro"):
                receipt, episodes = policy_cases(training / model, panel, prior[model]["after"])
                if model == "qwen":
                    tokenizer = AutoTokenizer.from_pretrained(ACTOR, revision=receipt["actor"]["actor_revision"], local_files_only=True)
                else:
                    source, weights = checkpoint(root)
                    if weights["revision"] != receipt["actor"]["actor_revision"]:
                        raise ValueError("The Ouro tokenizer does not match the evaluated actor")
                    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
                output = out / model
                output.mkdir()
                result[model] = measure(tokenizer, teacher, verifier, episodes, output, protocol["student_policy_rl"], config)
                save(output / "summary.json", result[model])
    finally:
        teacher.close()
    save(out / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
