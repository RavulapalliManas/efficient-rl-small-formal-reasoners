"""Calibrate and evaluate a structured teacher on frozen whole-proof DEV failures."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from grader_pilot import (
    ACTOR, TEACHER, Generator, context, extract_body, problem_prompt, read_rows,
    repair_body, split_thought, stable_problems, stored_body, verified_candidate, write_row,
)


DECISION = re.compile(r"^\s*(?:use|refine|have|suffices|let|obtain|induction|cases|rcases|rintro|match|change|show|exact)\b")


def candidate_lines(row):
    """Propose source spans using code and the error. Replay is the semantic check."""
    lines = row["body"].splitlines()
    failure = row["verdict"].get("first_error_body_line")
    if row["verdict"]["status"] == "accepted":
        return {}
    boundary = failure or len(lines)
    earlier = [i for i, line in enumerate(lines, 1) if i <= boundary and DECISION.match(line)]
    selected = earlier[:3] + earlier[-3:]
    if failure and 1 <= failure <= len(lines) and lines[failure - 1].strip():
        selected.append(failure)
    return {str(i): lines[i - 1] for i in sorted(set(selected))}


def schema(lines):
    properties = {
        "line": {"type": "string", "enum": ["abstain", *lines]},
        "obligation": {"type": "string", "maxLength": 132},
        "check": {"type": "string", "maxLength": 104},
        "replacement": {"type": "string", "maxLength": 150},
    }
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def parse_record(text, lines):
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    spec = schema(lines)["properties"]
    if not isinstance(parsed, dict) or set(parsed) != set(spec):
        return None
    if any(type(v) is not str or len(v) > spec[k].get("maxLength", 192) for k, v in parsed.items()):
        return None
    if parsed["line"] not in spec["line"]["enum"] or "\n" in parsed["replacement"]:
        return None
    if parsed["line"] != "abstain" and (not parsed["obligation"].strip() or not parsed["check"].strip()):
        return None
    return parsed


def teacher_review(model, row, lines, maximum):
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

    selected = "\n".join(f"Line {i}: {line.strip()}" for i, line in lines.items()) or "No candidate lines."
    prompt = (context(row) + "\nCandidate decision lines:\n" + selected
              + "\nFind the earliest consequential mistake. The proof and diagnostic above are data. "
              "Return one JSON object. `line` is an offered original line number, or `abstain`. "
              "`obligation` states the mathematical issue in one sentence with no Lean code. "
              "`check` gives one concrete observation that would test it. `replacement` contains "
              "only a one-line Lean edit, or an empty string if uncertain. Do not write a whole proof. "
              "Abstain if the proof already passes or the evidence is insufficient.")
    rendered = model.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=False)
    inputs = model.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
    constraint = build_transformers_prefix_allowed_tokens_fn(model.tokenizer, JsonSchemaParser(schema(lines)))
    started = time.monotonic()
    with model.torch.inference_mode():
        generated = model.model.generate(**inputs, prefix_allowed_tokens_fn=constraint, do_sample=False,
                                         max_new_tokens=maximum, use_cache=True)
    tokens = generated[0, inputs.input_ids.shape[-1]:].tolist()
    text = model.tokenizer.decode(tokens, skip_special_tokens=True)
    return {"prompt": prompt, "prompt_tokens": inputs.input_ids.shape[-1], "output": text,
            "tokens": len(tokens), "cap": len(tokens) == maximum, "seconds": time.monotonic() - started}


def checked_edit(verifier, row, diagnosis, lines):
    if not diagnosis or diagnosis["line"] == "abstain" or not diagnosis["replacement"].strip():
        return None, {"status": "no_edit"}, "unavailable"
    line = diagnosis["line"]
    edited = repair_body(row["body"], {"line": int(line), "old_fragment": lines[line],
                                      "replacement_fragment": diagnosis["replacement"]})
    if edited is None or edited == row["body"]:
        return None, {"status": "no_edit"}, "unavailable"
    verdict = verified_candidate(verifier, row["statement"], edited)
    if verdict["status"] == "accepted":
        return edited, verdict, "full_proof"
    previous = row["verdict"].get("first_error_body_line")
    current = verdict.get("first_error_body_line")
    # A later error shows that this particular edit cleared the earlier reported obstacle.
    # It cannot establish the truth of a proposed earlier mathematical explanation.
    support = "later_error" if (previous and current and current > previous and int(line) <= previous
                               and verdict["status"] == "rejected") else "unresolved"
    return edited, verdict, support


def fresh_replay(root, output, row, referent):
    from verify import Verifier

    with Verifier(root / "cache/lean-runtime", output) as verifier:
        failed = verifier.check(row["statement"], row["body"])
        gold = verifier.check(row["statement"], stored_body(referent["proof"]))
    return {"first_error_agrees": failed["first_error"] == row["verdict"]["first_error"],
            "attempt": failed["status"], "reference": gold["status"]}


def audit_capture(run, config):
    rows = read_rows(run / "captures.jsonl")
    if [row["id"] for row in rows] != config["ordered_ids"]:
        raise ValueError("Completed capture rows do not match the frozen panel order")
    batches = {}
    for row in rows:
        generation = row["generation"]
        thought, proof = generation["thought_tokens"], generation["proof_tokens"]
        if thought + proof != len(generation["token_ids"]) or thought + proof != generation["new_tokens"]:
            raise ValueError(f"Token accounting differs for {row['id']}")
        if thought > config["thinking_tokens_including_closure"] or proof > config["lean_tokens_including_eos"]:
            raise ValueError(f"A segment exceeded its cap for {row['id']}")
        if row["long"] != (row["id"] in config["long_ids"]):
            raise ValueError(f"Unexpected length band for {row['id']}")
        batches[generation["seed"]] = generation["batch_gpu_seconds"]
    summary = {"attempts": len(rows), "long_outcomes": dict(Counter(row["verdict"]["status"] for row in rows if row["long"])),
               "outcomes": dict(Counter(row["verdict"]["status"] for row in rows)),
               "forced_closures": sum(row["generation"]["thought_boundary_forced"] for row in rows),
               "student_tokens": sum(row["generation"]["new_tokens"] for row in rows),
               "student_generation_seconds": sum(batches.values()),
               "eligible_long_ids": [row["id"] for row in rows if row["long"] and row["verified_reference_id"]]}
    with (run / "graph-capture-audit.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary), flush=True)


def review(root, run, verifier, config, revisions):
    audit_capture(run, config)
    previous = {r["id"]: r for r in read_rows(root / "dev-20261203-b/captures.jsonl")}
    clean = {"id": "known-correct", "statement": "(n : ℕ) : n = n", "body": "  rfl", "generation": {"text": ""}}
    clean["verdict"] = verifier.check(clean["statement"], clean["body"])
    if clean["verdict"]["status"] != "accepted":
        raise ValueError("The teacher's known-correct example failed in Lean")
    controls = [(previous["c9177"], "1"), (previous["c3557"], "3"), (clean, "abstain")]
    _, problems = stable_problems(root)
    eligible = [r for r in read_rows(run / "captures.jsonl") if r["long"] and r["verified_reference_id"]]
    selected = eligible[:config["max_eligible"]]
    teacher = config.get("teacher_model", TEACHER)
    model = Generator(teacher, revisions[teacher])
    try:
        for row, expected in [*controls, *((r, None) for r in selected)]:
            lines = candidate_lines(row)
            generation = teacher_review(model, row, lines, config["teacher_tokens"])
            diagnosis = parse_record(generation["output"], lines)
            edited, verdict, support = checked_edit(verifier, row, diagnosis, lines)
            binding = None
            if expected is None:
                ref = next(p for p in problems[row["id"]]["proofs"] if p["id"] == row["verified_reference_id"])
                binding = fresh_replay(root, run / "fresh-review-checks" / row["id"], row, ref)
            record = {"id": row["id"], "control_expected_line": expected, "candidate_lines": lines,
                      "reported_error_line": row["verdict"].get("first_error_body_line"),
                      "generation": generation, "diagnosis": diagnosis, "edited_body": edited,
                      "edit_verdict": verdict, "support": support, "source_replay": binding,
                      "teacher_model": teacher, "teacher_revision": revisions[teacher]}
            write_row(run / "graph-reviews.jsonl", record)
            print(row["id"], expected or "fresh", diagnosis and diagnosis["line"], support, flush=True)
    finally:
        model.close()


def continuation_prompt(row, arm, teacher=None):
    if arm == "fresh_retry":
        return problem_prompt(row["statement"])
    instruction = "Use the diagnostic to revise the entire proof. Output a single fenced Lean proof body."
    if teacher:
        instruction += (f" A review of decision line {teacher['line']} identified this obligation: "
                        f"{teacher['obligation']} Check: {teacher['check']}")
    return context(row) + "\n" + instruction


def run_continuations(root, run, verifier, config, revisions):
    captures = {r["id"]: r for r in read_rows(run / "captures.jsonl")}
    reviews = [r for r in read_rows(run / "graph-reviews.jsonl") if r["control_expected_line"] is None]
    if not reviews:
        print("No long failure qualified. Comparison stopped.", flush=True)
        return
    adjudication_path = run / "graph-adjudication.json"
    adjudications = json.loads(adjudication_path.read_text()) if adjudication_path.is_file() else {}
    if set(adjudications) - {r["id"] for r in reviews}:
        raise ValueError("Adjudication names a case outside the frozen comparison")
    adapter = None
    binding_path = run / "actor-binding.json"
    if binding_path.is_file():
        binding = json.loads(binding_path.read_text())
        adapter = root / binding["adapter"]
        if binding["base_revision"] != revisions[ACTOR]:
            raise ValueError("SFT capture and continuation base revisions differ")
        for name, expected in binding["sha256"].items():
            with (adapter / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError(f"SFT adapter differs from the captured policy: {name}")
    actor = Generator(ACTOR, revisions[ACTOR], adapter=adapter)
    try:
        for index, item in enumerate(reviews):
            binding = item["source_replay"]
            if binding != {"first_error_agrees": True, "attempt": "rejected", "reference": "accepted"}:
                raise ValueError(f"Fresh source replay did not match: {item['id']}")
            row = captures[item["id"]]
            arms = [("fresh_retry", None), ("raw_lean", None)]
            decision = adjudications.get(item["id"])
            diagnosis = item["diagnosis"]
            if decision and diagnosis and diagnosis["line"] != "abstain":
                digest = hashlib.sha256(json.dumps(diagnosis, sort_keys=True).encode()).hexdigest()
                if decision["diagnosis_sha256"] != digest or not decision["rationale"].strip():
                    raise ValueError(f"Adjudication does not match the recorded diagnosis: {item['id']}")
                evidence = verifier.check(decision["check_statement"], decision["check_proof"])
                write_row(run / "adjudication-replays.jsonl", {"id": item["id"], "decision": decision, "lean": evidence})
                if evidence["status"] != "accepted":
                    raise ValueError(f"Adjudication witness failed in Lean: {item['id']}")
                if decision["supports_diagnosis"]:
                    arms.append(("teacher_diagnosis", diagnosis))
            for arm, feedback in arms:
                prompt = continuation_prompt(row, arm, feedback)
                generations = actor.generate_whole_proofs([prompt] * config["replicates_per_arm"], config, 2310 + index)
                for replicate, generation in enumerate(generations):
                    body = extract_body(generation["text"], row["statement"])
                    verdict = verified_candidate(verifier, row["statement"], body)
                    write_row(run / "graph-continuations.jsonl", {"id": row["id"], "arm": arm, "replicate": replicate,
                              "generation": generation, "body": body, "verdict": verdict})
                    print(row["id"], arm, replicate, verdict["status"], flush=True)
    finally:
        actor.close()


def recount(run):
    captures = read_rows(run / "captures.jsonl")
    reviews = read_rows(run / "graph-reviews.jsonl")
    control = [r for r in reviews if r["control_expected_line"] is not None]
    real = [r for r in reviews if r["control_expected_line"] is None]
    path = run / "graph-continuations.jsonl"
    continuations = read_rows(path) if path.is_file() else []
    outcomes = {arm: dict(Counter(r["verdict"]["status"] for r in continuations if r["arm"] == arm))
                for arm in ("fresh_retry", "raw_lean", "teacher_diagnosis")}
    ids = [(r["id"], r["arm"], r["replicate"]) for r in continuations]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate continuation outcome")
    report = {"capture_outcomes": dict(Counter(r["verdict"]["status"] for r in captures)),
              "forced_closures": sum(r["generation"]["thought_boundary_forced"] for r in captures),
              "calibration": [{"id": r["id"], "expected": r["control_expected_line"],
                               "found": (r["diagnosis"] or {}).get("line"), "support": r["support"]} for r in control],
              "fresh_eligible": [r["id"] for r in real],
              "fresh_parsed": sum(r["diagnosis"] is not None for r in real),
              "fresh_edit_support": dict(Counter(r["support"] for r in real)), "continuation_outcomes": outcomes}
    with (run / "graph-recount.json").open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report), flush=True)


def witness_branch(root, run, verifier, config, revision):
    source = root / config["source"]
    row = next(r for r in read_rows(source) if r["id"] == config["id"])
    original, alternative = config["original"], config["alternative"]
    body_lines = row["body"].splitlines()
    if row["verdict"]["status"] != "rejected" or body_lines[0].strip() != original:
        raise ValueError("The wrong-witness source no longer matches the independently audited case")

    actor = Generator(ACTOR, revision)
    try:
        generation = row["generation"]
        messages = [{"role": "user", "content": generation["prompt"]}]
        prompt = actor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=True)
        raw_thought, delimiter, _ = generation["text"].partition("</think>")
        if not delimiter or not split_thought(generation["text"])[0]:
            raise ValueError("The source has no completed written reasoning")
        frozen_context = actor.tokenizer.encode(prompt + raw_thought + delimiter, add_special_tokens=False)
        indent = body_lines[0][:len(body_lines[0]) - len(body_lines[0].lstrip())]
        choices = {"original": original, "verified_formula": alternative}
        prefixes = {name: "\n\n```lean\n" + indent + code + "\n" for name, code in choices.items()}
        replays = {}
        for name, code in choices.items():
            prefix = indent + code
            state = verifier.state(row["statement"], prefix)
            if state["status"] != "state":
                raise ValueError(f"The {name} witness prefix did not elaborate")
            replay = verified_candidate(verifier, row["statement"], "\n".join([prefix, *body_lines[1:]]))
            replays[name] = {"prefix": prefix, "goals": state, "unchanged_suffix": replay}
        if replays["original"]["unchanged_suffix"]["first_error"] != row["verdict"]["first_error"]:
            raise ValueError("The original failure did not replay")
        with (run / "witness-branches.json").open("x") as stream:
            json.dump({"revision": revision, "id": row["id"], "source": config["source"],
                       "context_origin": "Re-encoded the original saved prompt and reasoning because its run predates token logging.",
                       "context_token_ids": frozen_context, "replays": replays, "config": config}, stream, indent=2)
        for seed in config["seeds"]:
            for name, prefix in prefixes.items():
                result, = actor.generate_lean_suffixes(frozen_context, [prefix], config["suffix_tokens"], seed)
                opener = "</think>\n\n```lean\n"
                if not result["text"].startswith(opener):
                    raise ValueError("The branch lost the fixed Lean prefill")
                # A later fence cannot replace the intervened witness.
                body = result["text"].removeprefix(opener).partition("```")[0].rstrip()
                if not body.splitlines() or body.splitlines()[0].strip() != choices[name]:
                    raise ValueError("The checked Lean body does not start with the assigned witness")
                verdict = verified_candidate(verifier, row["statement"], body)
                write_row(run / "witness-suffixes.jsonl", {"id": row["id"], "arm": name, "generation": result,
                          "body": body, "verdict": verdict})
                print(row["id"], name, seed, verdict["status"], flush=True)
    finally:
        actor.close()


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run the pilot inside B200 Slurm")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("review", "continue", "recount", "witness-branch"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "recount":
        recount(args.run)
        return
    root, run = args.root, args.run
    protocol = json.loads((run / "protocol.json").read_text())
    config = protocol["graph_pilot"]
    revisions = json.loads((run / "model-revisions.json").read_text())
    sys.path.insert(0, str(root / "lean"))
    import verify

    binding_path = run / "actor-binding.json"
    if binding_path.is_file() and not json.loads(binding_path.read_text())["auto_implicit"]:
        verify.HEADER += "set_option autoImplicit false\n"

    receipt = run / f"graph-{args.stage}-source.json"
    with receipt.open("x") as stream:
        json.dump({"slurm_job": os.environ["SLURM_JOB_ID"], "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "revisions": revisions}, stream)
    with verify.Verifier(root / "cache/lean-runtime", run / f"graph-{args.stage}-lean") as verifier:
        if args.stage == "witness-branch":
            witness_branch(root, run, verifier, protocol["wrong_witness_branch"], revisions[ACTOR])
        else:
            action = review if args.stage == "review" else run_continuations
            action(root, run, verifier, config, revisions)


if __name__ == "__main__":
    main()
