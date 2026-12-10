"""Measure validated continuation values around model-sampled Lean decisions."""

import argparse
import json
import os
from pathlib import Path
import re

from grader_pilot import ACTOR, Generator, read_rows, verified_candidate, write_row
from reward_viability import FENCE
import verify
from whole_proof_sft import digest_file, save


OPENING_DECISION = re.compile(
    r"(?:have|suffices|let|obtain)\s.+\bby\s*$|(?:case|next)\b.*=>\s*$|·(?:\s*$|\s*--)"
)


def first_block(text):
    code = text.partition("```")[0]
    consumed, depth = 0, None
    for line in code.splitlines(keepends=True):
        visible = line.strip()
        if visible and not visible.startswith(("--", "/-")):
            indent = len(line) - len(line.lstrip())
            if depth is not None and indent <= depth:
                return code[:consumed].rstrip()
            if depth is None:
                depth = indent
        consumed += len(line)
    return code.rstrip() if depth is not None else ""


def decision(tokenizer, rollout, max_tokens, include_headings=False):
    generation = rollout["generation"]
    anchor = generation["prefix_token_ids"]
    prefix = tokenizer.decode(anchor, skip_special_tokens=False)
    source = generation["text"].removeprefix("</think>")
    if not source.startswith(prefix):
        raise ValueError("The stored generated proof does not have its recorded prefix")
    suffix = source[len(prefix):]
    block = first_block(suffix)
    candidates = [("whole_block", block)] if block else []
    if include_headings and block:
        consumed = ""
        for line in suffix.splitlines(keepends=True):
            consumed += line
            stripped = line.strip()
            if stripped and not stripped.startswith(("--", "/-")):
                if OPENING_DECISION.match(stripped):
                    candidates.insert(0, ("proof_heading", consumed.rstrip()))
                break
    tail = generation["suffix_token_ids"][:max_tokens]
    targets = {candidate.rstrip(): kind for kind, candidate in reversed(candidates)}
    if targets:
        for stop in range(1, len(tail) + 1):
            decoded = tokenizer.decode(anchor + tail[:stop], skip_special_tokens=False)
            if decoded.startswith(prefix):
                kind = targets.get(decoded[len(prefix):].rstrip())
                if kind is not None:
                    return {"text": decoded, "prefix_ids": anchor + tail[:stop], "action_token_ids": tail[:stop],
                            "kind": kind, "source_seed": generation["seed"], "source_verdict": rollout["verdict"]["status"]}
    return None


def complete_body(text):
    opener = "</think>" + FENCE
    if not text.startswith(opener):
        raise ValueError("The variant does not begin with the known Lean fence")
    return text.removeprefix(opener).partition("```")[0].rstrip()


def distinct_choices(tokenizer, samples, max_tokens, include_headings):
    choices = {}
    for row in samples:
        item = decision(tokenizer, row, max_tokens, include_headings)
        if item is not None:
            choices.setdefault(item["text"].rstrip(), item)
    return list(choices.values())[:2]


def measure(actor, verifier, run, case, thought, choices, config):
    context = thought["prompt_token_ids"] + thought["token_ids"][:thought["thought_tokens"]]
    source_prompt = thought["prompt"]
    scores = {}
    for arm, item in choices:
        kept = verified_candidate(verifier, case["statement"], item["text"].removeprefix(FENCE).rstrip())
        if kept["status"] == "accepted":
            scores[arm] = {"accepted": 1, "attempts": 1, "source": "verified_terminal", "value": 1.0}
            write_row(run / "measurements.jsonl", {"id": case["id"], "arm": arm, "stage": "verified_terminal",
                      "decision": item, "verdict": kept, "context_token_ids": context, "prompt": source_prompt})
            continue
        solved = 0
        for seed in config["lookahead_seeds"]:
            roll, = actor.generate_lean_suffixes(context, [item["text"]], config["suffix_tokens"], seed,
                                                proof_prefix_token_ids=[item["prefix_ids"]])
            if not roll["text"].startswith("</think>" + item["text"]):
                raise ValueError("Lookahead did not retain the original sampled decision")
            body = complete_body(roll["text"])
            merit = verified_candidate(verifier, case["statement"], body)
            solved += merit["status"] == "accepted"
            write_row(run / "measurements.jsonl", {"id": case["id"], "arm": arm, "stage": "lookahead",
                      "decision": item, "verdict": merit, "generation": roll,
                      "body": body, "context_token_ids": context, "prompt": source_prompt})
        sample_count = len(config["lookahead_seeds"])
        scores[arm] = {"accepted": solved, "attempts": sample_count, "source": "sampled", "value": solved / sample_count}
    baseline = scores["anchor"]["value"]
    deltas = {arm: score["value"] - baseline for arm, score in scores.items() if arm != "anchor"}
    result = {"id": case["id"], "group": case["group"], "scores": scores, "deltas": deltas}
    write_row(run / "values.jsonl", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-headings", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    source = root / ("train-anchors-20261203-b" if args.expanded else "train-anchors-20261203-a")
    run = root / ("train-progress-20261203-c" if args.expanded else
                  "train-progress-20261203-b" if args.include_headings else "train-progress-20261203-a")
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = dict(protocol["lean_progress_pilot"])
    if args.include_headings:
        config.update(protocol["lean_progress_heading_followup"])
    binding = json.loads((source / "run-config.json").read_text())
    adapter = root / "sft-20261203-a/adapter"
    if digest_file(adapter / "adapter_model.safetensors") != binding["adapter_sha256"]:
        raise ValueError("The source rollouts use a different student adapter")
    cases = json.loads((source / "anchor-manifest.json").read_text())["cases"]
    thoughts = {row["id"]: row["generation"] for row in read_rows(source / "thoughts.jsonl") if row["closed"]}
    rollouts = read_rows(source / "rollouts.jsonl")
    run.mkdir()
    save(run / "run-config.json", {"protocol": config, "slurm_job": os.environ["SLURM_JOB_ID"], "actor": binding,
         "source_sha256": {name: digest_file(source / name) for name in ("anchor-manifest.json", "thoughts.jsonl", "rollouts.jsonl")}})
    actor = Generator(ACTOR, binding["actor_revision"], adapter=adapter)
    verify.HEADER += "set_option autoImplicit false\n"
    measured, skipped = [], {}
    try:
        with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            for case in cases:
                item = case["id"]
                samples = [row for row in rollouts if row["id"] == item and row["arm"] == "verified_prefix"]
                extracted = distinct_choices(actor.tokenizer, samples, config["max_action_tokens"], args.include_headings)
                if args.include_headings and len(extracted) == 1:
                    blocks = distinct_choices(actor.tokenizer, samples, config["max_action_tokens"], False)
                    if len(blocks) == 2:
                        extracted = blocks
                if len(extracted) < 2:
                    skipped[item] = "insufficient_distinct_exact_decisions"
                    continue
                anchor = samples[0]["generation"]["prefix_token_ids"]
                if any(row["generation"]["prefix_token_ids"] != anchor for row in samples):
                    raise ValueError(f"Source branches do not share the same anchor for {item}")
                start = {"text": actor.tokenizer.decode(anchor, skip_special_tokens=False), "prefix_ids": anchor,
                         "action_token_ids": []}
                choices = [("anchor", start), *zip(("decision_1", "decision_2"), extracted)]
                measured.append(measure(actor, verifier, run, case, thoughts[item], choices, config))
    finally:
        actor.close()
    report = {"groups": len(measured), "skipped": skipped,
              "groups_with_distinct_action_values": sum(len(set(row["deltas"].values())) > 1 for row in measured)}
    save(run / "recount.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
