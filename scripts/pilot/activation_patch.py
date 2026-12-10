"""Test whether a pre-proof activation changes a Lean-verified completion."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path

import torch

from collect_progress import complete_body, decision
from grader_pilot import ACTOR, Generator, problem_prompt, read_rows, verified_candidate, write_row
from reward_viability import FENCE
import verify
from whole_proof_sft import digest_file, save


def outcome(actor, verifier, case, context, seed, config):
    roll, = actor.generate_lean_suffixes(context, [FENCE + case["prefix"]], config["suffix_tokens"], seed)
    body = complete_body(roll["text"])
    if not body.startswith(case["prefix"].rstrip()):
        raise ValueError("The intervention changed the supplied Lean proof prefix")
    result = {"id": case["id"], "context_token_ids": context, "generation": roll, "body": body,
              "verdict": verified_candidate(verifier, case["statement"], body)}
    choice = decision(actor.tokenizer, result, config["decision_tokens"], include_headings=True)
    result["decision"] = choice
    return result


def candidates(actor, verifier, run, case, config):
    prompt = problem_prompt(case["statement"])
    limits = {"thinking_tokens_including_closure": config["reasoning_tokens"], "lean_tokens_including_eos": 1}
    revisions = []
    closure = actor.tokenizer.encode("</think>", add_special_tokens=False)
    for seed in config["discovery_thought_seeds"]:
        thought, = actor.generate_whole_proofs([prompt], limits, seed)
        context = thought["prompt_token_ids"] + thought["token_ids"][:thought["thought_tokens"]]
        if context[-1:] != closure:
            write_row(run / "discovery.jsonl", {"id": case["id"], "thought": thought, "state": "no reasoning boundary"})
            continue
        sample = outcome(actor, verifier, case, context, config["discovery_proof_seed"], config)
        record = {**sample, "thought": thought}
        revisions.append(record)
        write_row(run / "discovery.jsonl", record)
    for good in revisions:
        if good["verdict"]["status"] != "accepted":
            continue
        for bad in revisions:
            if bad["verdict"]["status"] == "rejected" and good["context_token_ids"] != bad["context_token_ids"]:
                return good, bad
    return None


@contextmanager
def one_patch(layer, expected_tokens, vector):
    calls = []

    def patch(module, arguments, output):
        if calls:
            return None
        if not isinstance(output, torch.Tensor) or tuple(output.shape[:2]) != (1, expected_tokens):
            raise ValueError("The patch did not target the complete pre-proof prefill")
        calls.append(True)
        changed = output.clone()
        if vector is not None:
            if vector.ndim == 1:
                changed[0, -1] = vector.to(changed)
            else:
                width = vector.shape[0]
                if vector.ndim != 2 or width < 1 or width > expected_tokens or vector.shape[1] != changed.shape[-1]:
                    raise ValueError("The residual span differs from the requested prefill positions")
                changed[0, -width:] = vector.to(changed)
        return changed

    handle = layer.register_forward_hook(patch)
    try:
        yield
    finally:
        handle.remove()
    if len(calls) != 1:
        raise ValueError("The chosen layer never received the pre-proof context")


def read_vector(actor, layer, case, context):
    captured = []

    def capture(module, arguments, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError("Expected a residual tensor")
        captured.append(output[0, -1].detach().clone())

    tokens = context + actor.tokenizer.encode(FENCE + case["prefix"], add_special_tokens=False)
    inputs = torch.tensor([tokens], dtype=torch.long, device="cuda")
    handle = layer.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            actor.model(input_ids=inputs, use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError("The activation capture crossed multiple prefill calls")
    return captured[0], len(tokens)


def read_lean_span(actor, layer, case, context, config):
    prefix = FENCE + case["prefix"]
    prefix_ids = actor.tokenizer.encode(prefix, add_special_tokens=False)
    width = len(context) + len(prefix_ids)
    span = min(config["max_shared_prefix_span"], len(prefix_ids))
    if span < 2:
        raise ValueError("The aligned Lean prefix is too short for a span intervention")
    captured = []

    def capture(module, arguments, output):
        if not isinstance(output, torch.Tensor) or tuple(output.shape[:2]) != (1, width):
            raise ValueError("Cached prefill did not cover the exact saved Lean span")
        captured.append(output[0, -span:].detach().clone())

    handle = layer.register_forward_hook(capture)
    try:
        roll, = actor.generate_lean_suffixes(context, [prefix], 1, config["capture_seed"])
    finally:
        handle.remove()
    if len(captured) != 1 or roll["prefix_token_ids"] != prefix_ids:
        raise ValueError("The span capture changed the original Lean prefix")
    return captured[0], width


def compare(actor, verifier, run, layer, case, pair, config):
    good, bad = pair
    donor, recipient = [row["context_token_ids"] for row in (good, bad)]
    span_patch = "max_shared_prefix_span" in config
    if span_patch:
        good_vector, good_width = read_lean_span(actor, layer, case, donor, config)
        bad_vector, bad_width = read_lean_span(actor, layer, case, recipient, config)
    else:
        good_vector, good_width = read_vector(actor, layer, case, donor)
        bad_vector, bad_width = read_vector(actor, layer, case, recipient)
    distance = (good_vector.float() - bad_vector.float()).norm()
    if not torch.isfinite(distance) or distance.item() == 0:
        return {"state": "identical_site", "outcomes": {}}
    rng = torch.Generator(device="cuda").manual_seed(config["noise_seed"])
    noise = torch.randn(bad_vector.shape, generator=rng, device="cuda")
    random_patch = bad_vector.float() + noise / noise.norm() * distance
    rows = []
    for seed in config["test_proof_seeds"]:
        raw = outcome(actor, verifier, case, recipient, seed, config)
        with one_patch(layer, bad_width, None):
            sham = outcome(actor, verifier, case, recipient, seed, config)
        write_row(run / "patches.jsonl", {**raw, "arm": "recipient"})
        write_row(run / "patches.jsonl", {**sham, "arm": "sham"})
        if raw["generation"]["suffix_token_ids"] != sham["generation"]["suffix_token_ids"]:
            return {"state": "sham_disagreement", "outcomes": {}}
        rows.extend([("recipient", raw["verdict"]["status"]), ("sham", sham["verdict"]["status"])])
        donor_baseline = outcome(actor, verifier, case, donor, seed, config)
        write_row(run / "patches.jsonl", {**donor_baseline, "arm": "donor"})
        rows.append(("donor", donor_baseline["verdict"]["status"]))
        interventions = [
            ("good_to_bad", recipient, bad_width, good_vector),
            ("matched_noise", recipient, bad_width, random_patch),
            ("bad_to_good", donor, good_width, bad_vector),
        ]
        if span_patch:
            interventions.append(("good_to_bad_last_token", recipient, bad_width, good_vector[-1]))
        for name, context, width, vector in interventions:
            with one_patch(layer, width, vector):
                patched = outcome(actor, verifier, case, context, seed, config)
            write_row(run / "patches.jsonl", {**patched, "arm": name})
            rows.append((name, patched["verdict"]["status"]))
    counts = {}
    for arm, status in rows:
        counts.setdefault(arm, Counter())[status] += 1
    return {"state": "completed", "site_l2_distance": distance.item(), "prefix_span_tokens": good_vector.shape[0] if span_patch else 1,
            "donor_thought_seed": good["thought"]["seed"], "recipient_thought_seed": bad["thought"]["seed"],
            "outcomes": {name: dict(counter) for name, counter in counts.items()}}


def archived_pair(source, case, config, binding):
    historic = json.loads((source / "run-config.json").read_text())
    reported = json.loads((source / "summary.json").read_text())[case["id"]]
    if (int(historic["slurm_job"]) != config["reference_job"] or historic["actor"] != binding
            or historic["layer_index"] != config["layer_index"] or reported["state"] != "completed"):
        raise ValueError("The original activation pair used a different actor, site or reference job")
    source_data = source / "discovery.jsonl"
    discoveries = [row for row in read_rows(source_data) if row["id"] == case["id"] and "verdict" in row]
    pair = []
    for name, expected in (("donor", "accepted"), ("recipient", "rejected")):
        row, = [entry for entry in discoveries if entry["thought"]["seed"] == reported[f"{name}_thought_seed"]]
        if (row["verdict"]["status"] != expected or row["generation"]["seed"] != historic["protocol"]["discovery_proof_seed"]
                or row["generation"]["budget"] != config["suffix_tokens"] or not row["body"].startswith(case["prefix"].rstrip())):
            raise ValueError("The saved reasoning pair does not support the original verified branch contrast")
        pair.append(row)
    if (pair[0]["generation"]["prefix_token_ids"] != pair[1]["generation"]["prefix_token_ids"]
            or pair[0]["context_token_ids"] == pair[1]["context_token_ids"]):
        raise ValueError("The archived branches do not share their Lean prefix or have distinct reasoning")
    return tuple(pair), digest_file(source_data)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived-span", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    source = root / "train-anchors-20261203-a"
    original_run = root / "train-activation-20261203-a"
    run = root / "train-activation-span-20261204-a" if args.archived_span else original_run
    config = json.loads((Path(__file__).parent / "protocol.json").read_text())[
        "activation_span_patch" if args.archived_span else "activation_patch"]
    binding = json.loads((source / "run-config.json").read_text())
    initial = root / "sft-20261203-a/adapter"
    if digest_file(initial / "adapter_model.safetensors") != binding["adapter_sha256"]:
        raise ValueError("The anchored results used a different SFT policy")
    cases = {row["id"]: row for row in json.loads((source / "anchor-manifest.json").read_text())["cases"]}
    actor = Generator(ACTOR, binding["actor_revision"], adapter=initial)
    layers = actor.model.get_base_model().model.language_model.layers
    index = config["layer_index"] if args.archived_span else int(len(layers) * config["layer_fraction"])
    layer = layers[index]
    verify.HEADER += "set_option autoImplicit false\n"
    run.mkdir()
    receipt = {"protocol": config, "actor": binding, "layer_index": index,
               "source_manifest_sha256": digest_file(source / "anchor-manifest.json"), "slurm_job": os.environ["SLURM_JOB_ID"]}
    frozen_pair = None
    if args.archived_span:
        frozen_pair, receipt["source_discovery_sha256"] = archived_pair(original_run, cases[config["id"]], config, binding)
        prefix = FENCE + cases[config["id"]]["prefix"]
        if actor.tokenizer.encode(prefix, add_special_tokens=False) != frozen_pair[0]["generation"]["prefix_token_ids"]:
            raise ValueError("The current generator does not tokenize the archived Lean prefix identically")
    save(run / "run-config.json", receipt)
    summary = {}
    try:
        with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            for item in ([config["id"]] if args.archived_span else config["ids"]):
                case = cases[item]
                pair = frozen_pair if args.archived_span else candidates(actor, verifier, run, case, config)
                summary[item] = compare(actor, verifier, run, layer, case, pair, config) if pair else {
                    "state": "no_distinct_native_reasoning_pair"
                }
                print(item, json.dumps(summary[item]), flush=True)
    finally:
        actor.close()
    save(run / "summary.json", summary)


if __name__ == "__main__":
    main()
