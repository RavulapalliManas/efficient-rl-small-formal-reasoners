"""Compare independently checked mathematical hints against matched retry controls."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from grader_pilot import ACTOR, Generator, extract_body, problem_prompt, read_rows, stable_problems, stored_body, verified_candidate, write_row
from graph_pilot import continuation_prompt
import verify
from whole_proof_sft import digest_file, save


def trial_prompt(row, arm, excerpt):
    if arm in ("fresh_retry", "raw_lean"):
        return continuation_prompt(row, arm)
    return continuation_prompt(row, "raw_lean") + "\nA checked observation about the witness on line 1:\n" + excerpt


def retry_prompt(row, hint, show_failed, excerpt_characters):
    prompt = problem_prompt(row["statement"])
    if show_failed:
        body = row["body"][:excerpt_characters]
        prompt += "\nEarlier failed Lean proof excerpt:\n" + json.dumps(body, ensure_ascii=False)
    return (prompt + "\nLean diagnostic from that earlier attempt:\n"
            + json.dumps(row["verdict"]["first_error"], ensure_ascii=False)
            + "\nProof planning note:\n" + hint + "\nWrite a full proof body for the original theorem.")


def context_comparison(root, protocol):
    config = protocol["checked_hint_context"]
    run = root / "dev-20261203-checked-hint-context-a"
    run.mkdir()
    _, problems = stable_problems(root)
    binding = json.loads((root / "train-anchors-20261203-a/run-config.json").read_text())
    sft = root / "sft-20261203-a/adapter"
    if digest_file(sft / "adapter_model.safetensors") != binding["adapter_sha256"]:
        raise ValueError("The SFT adapter differs from the archived student")
    limits = {**protocol["graph_pilot"], "force_lean_fence": True}
    sources = {case["source"]: digest_file(root / case["source"]) for case in config["cases"]}
    save(run / "run-config.json", {"slurm_job": os.environ["SLURM_JOB_ID"], "protocol": config, "limits": limits,
                                   "sources_sha256": sources, "actor": binding})
    verify.HEADER += "set_option autoImplicit false\n"
    outcomes = {}
    with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
        checked = []
        for case in config["cases"]:
            item = case["id"]
            originals = [row for row in read_rows(root / case["source"]) if row["id"] == item]
            if len(originals) != 1 or originals[0]["statement"] != problems[item]["statement"]:
                raise ValueError(f"Missing or changed source theorem at {item}")
            original, = originals
            before = verifier.check(original["statement"], original["body"])
            reference = next(proof for proof in problems[item]["proofs"] if proof["id"] == original["verified_reference_id"])
            positive = verifier.check(original["statement"], stored_body(reference["proof"]))
            hint_check = verifier.check(case["check_statement"], case["check_body"])
            if (before["status"] != "rejected" or before["first_error"] != original["verdict"]["first_error"]
                    or case["diagnostic_contains"] not in (before["first_error"] or "")
                    or (case.get("known_decision") and case["known_decision"] not in original["body"])
                    or positive["status"] != "accepted" or hint_check["status"] != "accepted"):
                raise ValueError(f"The original failure, known proof or mathematical hint did not replay for {item}")
            checked.append((case, original))
            write_row(run / "checks.jsonl", {"id": item, "failure": before, "reference": positive, "hint_check": hint_check})
            print(json.dumps({"id": item, "source_failure": "replayed", "reference": "accepted", "hint_check": "accepted"}), flush=True)

        actor = Generator(ACTOR, binding["actor_revision"], adapter=sft)
        try:
            def hint_size(hint):
                return len(actor.tokenizer.encode(hint, add_special_tokens=False))

            for case, original in checked:
                target_length = hint_size(case["hint"])
                neutral = min(config["neutral_hints"], key=lambda hint: abs(hint_size(hint) - target_length))
                labels = {}
                for show_failed in (False, True):
                    for kind, hint in (("neutral", neutral), ("checked", case["hint"])):
                        arm = ("failed_" if show_failed else "scratch_") + kind
                        prompt = retry_prompt(original, hint, show_failed, config["excerpt_characters"])
                        labels[arm] = Counter()
                        for seed in config["seeds"]:
                            generation, = actor.generate_whole_proofs([prompt], limits, seed)
                            body = extract_body(generation["text"], original["statement"])
                            verdict = verified_candidate(verifier, original["statement"], body)
                            labels[arm][verdict["status"]] += 1
                            repeated = bool(verdict.get("first_error") == original["verdict"]["first_error"])
                            write_row(run / "outcomes.jsonl", {"id": case["id"], "arm": arm, "hint_tokens": hint_size(hint),
                                      "hint": hint, "generation": generation, "body": body, "verdict": verdict,
                                      "same_exact_diagnostic": repeated})
                            print(json.dumps({"id": case["id"], "arm": arm, "seed": seed, "status": verdict["status"],
                                              "same_exact_diagnostic": repeated}), flush=True)
                outcomes[case["id"]] = labels
        finally:
            actor.close()
    save(run / "summary.json", outcomes)
    print(json.dumps(outcomes), flush=True)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-comparison", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    run = root / "dev-20261203-verified-excerpt-a"
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    if args.context_comparison:
        context_comparison(root, protocol)
        return
    config = protocol["verified_teacher_excerpt"]
    source = root / "dev-20261203-b/captures.jsonl"
    failure = next(row for row in read_rows(source) if row["id"] == config["id"])
    diagnosis = root / "dev-20261203-qwen-diagnosis-only-a/diagnoses.jsonl"
    review = next(row for row in read_rows(diagnosis)
                  if row["id"] == config["id"] and row["mode"] == config["response_mode"])
    excerpt = config["excerpt"]
    if excerpt not in review["diagnosis"]:
        raise ValueError("The candidate excerpt does not occur verbatim in the saved response")
    if failure["body"].splitlines()[0].strip() != "use (k * k - k) / 2":
        raise ValueError("The stored model attempt has a different first decision")
    sft = root / "sft-20261203-a/adapter"
    binding = json.loads((root / "train-anchors-20261203-a/run-config.json").read_text())
    adapter_hash = digest_file(sft / "adapter_model.safetensors")
    if adapter_hash != binding["adapter_sha256"]:
        raise ValueError("The SFT checkpoint differs from previous student controls")
    verify.HEADER += "set_option autoImplicit false\n"
    run.mkdir()
    save(run / "run-config.json", {"protocol": config, "slurm_job": os.environ["SLURM_JOB_ID"],
         "actor": binding, "diagnoses_sha256": digest_file(diagnosis), "capture_sha256": digest_file(source)})
    outcomes = {}
    with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
        witness = verifier.check(": ¬ Nat.ModEq (2 * (2 : ℕ)^2) (2 * ((2 * 2 - 2) / 2) + 2) 0", "  decide")
        if witness["status"] != "accepted":
            raise ValueError("The independent arithmetic test of the cited diagnosis did not replay")
        save(run / "excerpt-check.json", {"id": failure["id"], "excerpt": excerpt, "verdict": witness})
        actor = Generator(ACTOR, binding["actor_revision"], adapter=sft)
        try:
            limits = {**protocol["graph_pilot"], "force_lean_fence": True}
            for arm in config["arms"]:
                prompt = trial_prompt(failure, arm, excerpt)
                results = Counter()
                for seed in config["seeds"]:
                    generation, = actor.generate_whole_proofs([prompt], limits, seed)
                    body = extract_body(generation["text"], failure["statement"])
                    verdict = verified_candidate(verifier, failure["statement"], body)
                    results[verdict["status"]] += 1
                    write_row(run / "outcomes.jsonl", {"id": failure["id"], "arm": arm, "generation": generation,
                              "body": body, "verdict": verdict})
                    print(arm, seed, verdict["status"], flush=True)
                outcomes[arm] = dict(results)
        finally:
            actor.close()
    save(run / "summary.json", outcomes)
    print(json.dumps(outcomes), flush=True)


if __name__ == "__main__":
    main()
