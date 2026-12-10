"""Measure verifiable completion signal on previously unused TRAIN groups."""

from collections import Counter
import argparse
import json
import os
from pathlib import Path
import textwrap

from grader_pilot import ACTOR, Generator, problem_prompt, read_rows, stored_body, verified_candidate, write_row
import verify
from whole_proof_sft import bands, digest_file, frozen_train, save, seed_order


FENCE = "\n\n```lean\n"


def open_prefix(statement, body, verifier, tokenizer, suffix_budget, skip_latest=0):
    lines = textwrap.dedent(body).strip("\n").splitlines()
    boundaries = [i for i, line in enumerate(lines) if i and line and not line[0].isspace()
                  and not line.startswith(("--", "/-"))]
    if skip_latest:
        boundaries = boundaries[:-skip_latest]
    for i in reversed(boundaries[-4:]):
        remaining = "\n".join(lines[i:])
        if len(tokenizer.encode(remaining, add_special_tokens=False)) >= suffix_budget:
            continue
        prefix = textwrap.indent("\n".join(lines[:i]), "  ").rstrip() + "\n"
        state = verifier.state(statement, prefix)
        if state["status"] == "state":
            return prefix, state
    return None


def select_anchors(root, sft, verifier, tokenizer, config):
    catalogue = root / "graph-v1/train-catalogue-v4.csv"
    expected = (root / "graph-v1/train-catalogue-v4.sha256").read_text().split()[0]
    problems, entries, train_sha = frozen_train(root, catalogue, expected)
    prepared = sft / "sft-train.jsonl"
    training_receipt = json.loads((sft / "sft-input-receipt.json").read_text())
    if digest_file(prepared) != training_receipt["sha256"]:
        raise ValueError("The original SFT training groups have changed")
    excluded = {row["group"] for row in read_rows(prepared)}
    prior = config.get("excluded_anchor_run")
    if prior:
        prior_cases = json.loads((root / prior / "anchor-manifest.json").read_text())["cases"]
        excluded.update(row["group"] for row in prior_cases)
    exclusion_count = len(excluded)
    selected, checked = [], Counter()
    wanted = config["examples_per_band"]
    for concept, band, pool in bands(entries):
        if band not in wanted:
            continue
        picked = 0
        cell = f"{concept}/{band}"
        for entry in sorted(pool, key=lambda row: seed_order(config["selection_seed"], row["id"])):
            if picked >= wanted[band] or checked[cell] >= config["screen_limit_per_cell"]:
                break
            item = problems[entry["id"]]
            if item["group"] in excluded:
                continue
            checked[cell] += 1
            proof = next(row for row in item["proofs"] if row["id"] == entry["shortest_proof_id"])
            body = stored_body(proof["proof"])
            good = verified_candidate(verifier, item["statement"], body)
            if good["status"] != "accepted":
                continue
            candidate = open_prefix(item["statement"], body, verifier, tokenizer, config["suffix_tokens"],
                                    config.get("skip_latest_boundaries", 0))
            if candidate is None:
                continue
            prefix, state = candidate
            selected.append({"id": item["id"], "group": item["group"], "statement": item["statement"],
                             "cell": cell, "proof_id": proof["id"], "reference_verdict": good,
                             "prefix": prefix, "prefix_state": state})
            excluded.add(item["group"])
            picked += 1
    return {"train_digest": train_sha, "excluded_groups": exclusion_count,
            "scanned": dict(checked), "cases": selected}


def attempt(actor, verifier, run, case, config):
    prompt = problem_prompt(case["statement"])
    # Request one extra sampled token to reuse the existing two-phase decoder.
    # The actual continuation arms both start from the saved reasoning boundary.
    limits = {"thinking_tokens_including_closure": config["reasoning_tokens"], "lean_tokens_including_eos": 1}
    thought, = actor.generate_whole_proofs([prompt], limits, config["thought_seed"])
    context = thought["prompt_token_ids"] + thought["token_ids"][:thought["thought_tokens"]]
    closure = actor.tokenizer.encode("</think>", add_special_tokens=False)
    write_row(run / "thoughts.jsonl", {"id": case["id"], "generation": thought, "closed": context[-1:] == closure})
    if context[-1:] != closure:
        print(case["id"], "no reasoning delimiter", flush=True)
        return
    prefixes = {"empty": "", "verified_prefix": case["prefix"]}
    for seed in config["suffix_seeds"]:
        for arm in config.get("arms", ("empty", "verified_prefix")):
            given = prefixes[arm]
            roll, = actor.generate_lean_suffixes(context, [FENCE + given], config["suffix_tokens"], seed)
            opener = "</think>" + FENCE
            if not roll["text"].startswith(opener + given):
                raise ValueError(f"The decoded prefix differs from the intervention: {case['id']} {arm}")
            body = roll["text"].removeprefix(opener).partition("```")[0].rstrip()
            verdict = verified_candidate(verifier, case["statement"], body)
            write_row(run / "rollouts.jsonl", {"id": case["id"], "group": case["group"], "arm": arm,
                      "body": body, "generation": roll, "verdict": verdict})
            print(case["id"], arm, seed, verdict["status"], flush=True)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 Slurm allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    sft = root / "sft-20261203-a"
    run = root / ("train-anchors-20261203-b" if args.expanded else "train-anchors-20261203-a")
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = dict(protocol["train_reward_viability"])
    if args.expanded:
        config.update(protocol["train_reward_expansion"])
    binding = json.loads((root / "model-revisions.json").read_text())
    adapter = sft / "adapter"
    run.mkdir()
    save(run / "run-config.json", {"protocol": config, "slurm_job": os.environ["SLURM_JOB_ID"],
         "actor_revision": binding[ACTOR], "adapter_sha256": digest_file(adapter / "adapter_model.safetensors")})
    verify.HEADER += "set_option autoImplicit false\n"
    actor = Generator(ACTOR, binding[ACTOR], adapter=adapter)
    try:
        with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            manifest = select_anchors(root, sft, verifier, actor.tokenizer, config)
            save(run / "anchor-manifest.json", manifest)
            for case in manifest["cases"]:
                attempt(actor, verifier, run, case, config)
    finally:
        actor.close()
    path = run / "rollouts.jsonl"
    rollouts = read_rows(path) if path.is_file() else []
    outcomes = {arm: dict(Counter(row["verdict"]["status"] for row in rollouts if row["arm"] == arm))
                for arm in ("empty", "verified_prefix")}
    paired = {case["id"]: [row["verdict"]["status"] for row in rollouts
                          if row["id"] == case["id"] and row["arm"] == "verified_prefix"]
              for case in manifest["cases"]}
    report = {"selected": len(manifest["cases"]), "outcomes": outcomes,
              "groups_with_mixed_prefix_outcomes": sum("accepted" in values and len(set(values)) > 1
                                                       for values in paired.values())}
    save(run / "viability-recount.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
