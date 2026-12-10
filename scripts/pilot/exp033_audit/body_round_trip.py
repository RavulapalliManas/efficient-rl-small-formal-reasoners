"""Known-answer test of the text path of episode(): SFT target tokens -> decoded text -> Lean body -> digest.

For each in-sample panel theorem and each student, treat the SFT target tokens as a perfect generation. Follow the
text path of student_policy_rl.episode(): split at the reasoning delimiter, check the forced fence tokens, decode the
forced tokens and the tail, take the body with collect_progress.complete_body, and compare its digest
(frozen_student_controls.body_digest) with the stored reference digest of the panel. Tokenizer only. No model."""
import hashlib
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

FENCE = "\n\n```lean\n"                      # reward_viability.FENCE


def complete_body(text):                     # collect_progress.complete_body
    opener = "</think>" + FENCE
    if not text.startswith(opener):
        raise ValueError("The variant does not begin with the known Lean fence")
    return text.removeprefix(opener).partition("```")[0].rstrip()


def body_digest(body):                       # frozen_student_controls.body_digest
    lines = [line.rstrip() for line in body.strip("\n").splitlines()]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


base = Path(sys.argv[1])
cases = {case["id"]: case for case in json.loads((base / "controls/cases.json").read_text())["cases"]}
students = {"qwen": ("sftrows/qwen-sft-train.jsonl", "tok/qwen/tokenizer.json", "", "<|endoftext|>"),
            "ouro": ("sftrows/ouro-sft-train.jsonl", "tok/ouro/tokenizer.json", " ", "<|im_end|>")}
for model, (sft, tok, case_prefix, stop) in students.items():
    tokenizer = Tokenizer.from_file(str(base / tok))
    delimiter = tokenizer.encode("</think>", add_special_tokens=False).ids
    eos = tokenizer.encode(stop, add_special_tokens=False).ids
    assert len(delimiter) == 1 and len(eos) == 1
    forced = tokenizer.encode(FENCE + case_prefix, add_special_tokens=False).ids
    trained = {}
    for line in (base / sft).read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            trained[item["id"]] = item
    counts = {"theorems": 0, "one_delimiter": 0, "forced_tokens_follow": 0, "surface_starts_with_fence": 0,
              "body_equals_reference": 0, "closing_fence_in_body_text": 0, "ends_with_stop_token": 0}
    bad = []
    for case_id, case in cases.items():
        target = trained[case_id]["target_tokens"]
        counts["theorems"] += 1
        counts["one_delimiter"] += target.count(delimiter[0]) == 1
        cut = target.index(delimiter[0]) + 1
        follows = target[cut:cut + len(forced)] == forced
        counts["forced_tokens_follow"] += follows
        tail = target[cut + len(forced):]
        counts["ends_with_stop_token"] += tail[-1] in eos
        surface = tokenizer.decode(forced + (tail[:-1] if tail[-1] in eos else tail), skip_special_tokens=False)
        starts = surface.startswith(FENCE + case_prefix)
        counts["surface_starts_with_fence"] += starts
        body = complete_body("</think>" + surface) if starts else None
        same = body is not None and body_digest(body) == case["reference_body_sha256"]
        counts["body_equals_reference"] += same
        if not (follows and starts and same):
            bad.append(case_id)
    print(json.dumps({"student": model, "delimiter": delimiter, "stop": eos, "forced_token_ids": forced, **counts,
                      "failed_ids": bad[:10]}))
