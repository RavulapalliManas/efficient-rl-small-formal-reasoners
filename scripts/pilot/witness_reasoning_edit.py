"""Replace one saved reasoning sentence and resample the original Lean proof."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

from collect_progress import complete_body
from grader_pilot import ACTOR, Generator, extract_body, read_rows, verified_candidate, write_row
from reward_viability import FENCE
import verify
from whole_proof_sft import digest_file, save


FORMULA = r"[k0-9 ()+*^/\-]{1,160}"


def extract_witness(body):
    first = next((line.strip() for line in body.splitlines() if line.strip() and not line.lstrip().startswith("--")), "")
    match = re.fullmatch(rf"use\s+({FORMULA})", first)
    if not match:
        match = re.match(rf"(?:refine|exact)\s+⟨({FORMULA}),", first)
    return match[1].strip() if match else None


def witness_check(verifier, expression):
    if expression is None:
        return {"status": "unrecognized_witness_syntax"}
    if not re.fullmatch(FORMULA, expression):
        raise ValueError("The witness must be a simple Lean arithmetic expression in k")
    goal = f": (let k : ℕ := 2; (({expression}) : ℕ)) = 3 ∧ (let k : ℕ := 4; (({expression}) : ℕ)) = 14"
    return verifier.check(goal, "  decide")


def variants(tokenizer, prompt, thought, closure, config):
    span = config["original_sentence"]
    if thought.count(span) != 1:
        raise ValueError("The contradictory sentence was not found exactly once in the original reasoning")

    def encode(replacement):
        return tokenizer.encode(prompt + thought.replace(span, replacement, 1) + closure, add_special_tokens=False)

    original = encode(span)
    corrected = encode(config["corrected_sentence"])
    _, _, neutral = min((abs(len(ids) - len(corrected)), idx, ids)
                        for idx, ids in enumerate(map(encode, config["neutral_edits"])))
    return {"original": original, "corrected_sentence": corrected, "neutral_edit": neutral}


def shared_choice_width(first, second):
    width = next((i for i, (a, b) in enumerate(zip(first, second)) if a != b), min(len(first), len(second)))
    if width == min(len(first), len(second)):
        raise ValueError("The canonical Lean choices have no competing next token")
    return width


def candidate_scores(actor, context, choices):
    torch = actor.torch
    tokenizer = actor.tokenizer
    fence = tokenizer.encode(FENCE, add_special_tokens=False)
    tails = {}
    for role, code in choices.items():
        text = "  " + code + "\n"
        tail = tokenizer.encode(text, add_special_tokens=False)
        if tokenizer.decode(fence + tail, skip_special_tokens=False) != FENCE + text:
            raise ValueError("The candidate tokenization changed the forced Lean prefill")
        tails[role] = tail
    width = shared_choice_width(tails["wrong"], tails["correct"])
    prompt = context + fence
    results = {}
    with torch.inference_mode():
        common = torch.tensor([prompt + tails["wrong"][:width]], device="cuda")
        branch = actor.model(input_ids=common, use_cache=False, logits_to_keep=1).logits[0, -1].float().log_softmax(dim=-1)
        for role, tail in tails.items():
            sequence = torch.tensor([prompt + tail], device="cuda")
            positions = torch.arange(len(prompt) - 1, len(prompt) - 1 + len(tail), device=sequence.device)
            token_scores = actor.model(input_ids=sequence, use_cache=False, logits_to_keep=positions).logits[0].float()
            selected = token_scores.log_softmax(dim=-1).gather(1, sequence[0, -len(tail):].unsqueeze(1)).flatten()
            results[role] = {"tokens": tail, "log_probability": selected.sum().item(),
                             "first_divergent_token_log_probability": branch[tail[width]].item()}
    return {"shared_candidate_tokens": width, "candidates": results,
            "first_divergent_token_log_odds": results["correct"]["first_divergent_token_log_probability"]
                                             - results["wrong"]["first_divergent_token_log_probability"],
            "exact_sequence_log_odds": results["correct"]["log_probability"] - results["wrong"]["log_probability"]}


def strip_exact_duplicate_header(body, statement):
    header, marker, _ = body.lstrip("\n").partition(":= by")
    expected = f"theorem pilot {statement}"
    if not marker or " ".join(header.split()) != " ".join(expected.split()):
        return None
    # Only reparse the primary evaluator's first fenced body.
    return extract_body("</think>" + FENCE + body + "\n```", statement)


def replay_exact_headers(root, protocol):
    original = root / "dev-20261203-witness-reasoning-a"
    original_config = json.loads((original / "run-config.json").read_text())
    source_path = root / protocol["wrong_witness_branch"]["source"]
    if digest_file(source_path) != original_config["source_sha256"]:
        raise ValueError("The witness failure source changed before the replay")
    statement = next(r["statement"] for r in read_rows(source_path) if r["id"] == original_config["id"])
    path = original / "outcomes.jsonl"
    rows = read_rows(path)
    expected = {(arm, seed) for arm in original_config["contexts"] for seed in original_config["protocol"]["seeds"]}
    if len(rows) != len(expected) or {(r["arm"], r["generation"]["seed"]) for r in rows} != expected:
        raise ValueError("The original witness comparison is missing a paired episode")
    out = root / f"witness-header-replay-{os.environ['SLURM_JOB_ID']}"
    out.mkdir()
    summary = {arm: {"exact_headers": 0, "proof": Counter(), "witness_check": Counter()} for arm in original_config["contexts"]}
    verify.HEADER += "set_option autoImplicit false\n"
    with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
        for row in rows:
            revised = strip_exact_duplicate_header(row["body"], statement)
            verdict, witness = row["verdict"], row["witness_check"]
            if revised is not None:
                verdict = verified_candidate(verifier, statement, revised)
                witness = witness_check(verifier, extract_witness(revised))
            stats = summary[row["arm"]]
            stats["exact_headers"] += revised is not None
            stats["proof"][verdict["status"]] += 1
            stats["witness_check"][witness["status"]] += 1
            write_row(out / "replay.jsonl", {"id": row["id"], "arm": row["arm"], "seed": row["generation"]["seed"],
                      "header_removed": revised is not None, "original_verdict": row["verdict"],
                      "replayed_verdict": verdict, "witness_check": witness})
    save(out / "summary.json", {"outcomes_sha256": digest_file(path), "recount": summary})


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-exact-headers", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    if args.replay_exact_headers:
        replay_exact_headers(root, protocol)
        return
    config, parent = protocol["wrong_witness_reasoning_edit"], protocol["wrong_witness_branch"]
    source = root / parent["source"]
    historic = root / "dev-20261203-witness-a/witness-branches.json"
    frozen = json.loads(historic.read_text())
    row = next(r for r in read_rows(source) if r["id"] == parent["id"])
    if row["body"].splitlines()[0].strip() != parent["original"] or row["verdict"]["status"] != "rejected":
        raise ValueError("The archived proof no longer matches the wrong-witness record")
    thought, closure, _ = row["generation"]["text"].partition("</think>")
    if not closure or hashlib.sha256(thought.encode()).hexdigest() != config["thought_sha256"]:
        raise ValueError("The archived written reasoning has changed")
    actor = Generator(ACTOR, frozen["revision"])
    run = root / "dev-20261203-witness-reasoning-a"
    try:
        rendered = actor.tokenizer.apply_chat_template([{"role": "user", "content": row["generation"]["prompt"]}],
                                                      tokenize=False, add_generation_prompt=True, enable_thinking=True)
        contexts = variants(actor.tokenizer, rendered, thought, closure, config)
        if contexts["original"] != frozen["context_token_ids"]:
            raise ValueError("The unedited reasoning context differs from the earlier B200 replay")
        run.mkdir()
        save(run / "run-config.json", {"id": row["id"], "source_sha256": digest_file(source), "replay_sha256": digest_file(historic),
             "student_revision": frozen["revision"], "protocol": config, "slurm_job": os.environ["SLURM_JOB_ID"],
             "context_lengths": {arm: len(ids) for arm, ids in contexts.items()}, "contexts": contexts})
        counts = {arm: {"proof": Counter(), "witness_check": Counter()} for arm in contexts}
        scores = {arm: candidate_scores(actor, context, {"wrong": parent["original"], "correct": parent["alternative"]})
                  for arm, context in contexts.items()}
        save(run / "candidate-scores.json", scores)
        verify.HEADER += "set_option autoImplicit false\n"
        with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            good, bad = (extract_witness(parent[name]) for name in ("alternative", "original"))
            calibration = {"good": witness_check(verifier, good), "bad": witness_check(verifier, bad)}
            save(run / "witness-calibration.json", calibration)
            if calibration["good"]["status"] != "accepted" or calibration["bad"]["status"] != "rejected":
                raise ValueError("The known-correct and known-wrong witnesses must be separated by the Lean check")
            for seed in config["seeds"]:
                for arm, context in contexts.items():
                    roll, = actor.generate_lean_suffixes(context, [FENCE], config["proof_tokens"], seed)
                    body = complete_body(roll["text"])
                    proposed = extract_witness(body)
                    witness = witness_check(verifier, proposed)
                    verdict = verified_candidate(verifier, row["statement"], body)
                    counts[arm]["witness_check"][witness["status"]] += 1
                    counts[arm]["proof"][verdict["status"]] += 1
                    write_row(run / "outcomes.jsonl", {"id": row["id"], "arm": arm, "generation": roll, "witness": proposed,
                              "witness_check": witness, "body": body, "verdict": verdict})
                    print(json.dumps({"id": row["id"], "arm": arm, "seed": seed,
                                      "witness": witness["status"], "proof": verdict["status"]}), flush=True)
        save(run / "summary.json", counts)
    finally:
        actor.close()


if __name__ == "__main__":
    main()
