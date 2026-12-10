"""Separate Qwen generation ceilings from early stop and direct SFT planning loss."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from grader_pilot import ACTOR, Generator, problem_prompt, stable_problems, write_row
from student_policy_rl import episode
import verify
from whole_proof_sft import checked_sft_rows, digest_file, save, train


def reasoning_boundary(row, closing_token):
    target = row["target_tokens"]
    if target.count(closing_token) != 1:
        raise ValueError(f"Expected one reasoning boundary in the SFT target for {row['id']}")
    boundary = target.index(closing_token)
    if boundary + 1 >= len(target) - 1:
        raise ValueError(f"No supervised proof after the reasoning boundary for {row['id']}")
    return boundary


def mask_through_reasoning(row, closing_token):
    prefix, target = row["prefix_tokens"], row["target_tokens"]
    cut = reasoning_boundary(row, closing_token) + 1
    return {**row, "prefix_tokens": prefix + target[:cut], "target_tokens": target[cut:]}


def masked_sft(root, run, protocol, binding, closure_only=False):
    from transformers import AutoTokenizer

    original = root / "sft-20261203-a"
    config = protocol["whole_proof_sft"]
    rows, original_receipt = checked_sft_rows(original, config)
    tokenizer = AutoTokenizer.from_pretrained(ACTOR, revision=binding["actor_revision"], local_files_only=True)
    delimiter, = tokenizer.encode("</think>", add_special_tokens=False)
    train_run = run / ("closure-only-sft" if closure_only else "proof-only-sft")
    train_run.mkdir()
    path = train_run / "sft-train.jsonl"
    masked = 0
    for row in rows:
        if closure_only:
            adjusted = {**row, "masked_target_index": reasoning_boundary(row, delimiter)}
            masked += 1
        else:
            adjusted = mask_through_reasoning(row, delimiter)
            masked += len(row["target_tokens"]) - len(adjusted["target_tokens"])
        write_row(path, adjusted)
    save(train_run / "sft-input-receipt.json", {"sha256": digest_file(path), "original_rows_sha256": original_receipt["sha256"],
         "groups": len(rows), "masked_target_tokens": masked, "slurm_job": os.environ["SLURM_JOB_ID"]})
    train(train_run, config, binding["actor_revision"])
    return train_run / "adapter"


def caps(sample, actor):
    tail = sample["generation"]["suffix_token_ids"]
    return bool(sample["forced_closure_positions"]), bool(tail and tail[-1] not in actor._eos_ids())


def check_shared_prefix(before, after, arm):
    if before["prompt"] != after["prompt"] or before["seed"] != after["seed"]:
        raise ValueError("A cap comparison changed its prompt or seed")
    if arm == "longer_thinking":
        forced_closure, = before["forced_closure_positions"]
        if before["sequence"][:forced_closure] != after["sequence"][:forced_closure]:
            raise ValueError("Increasing the thinking cap changed the tokens before the old cap")
    elif before["sequence"] != after["sequence"][:len(before["sequence"])]:
        raise ValueError("Increasing the proof cap changed the prefix before the old cap")


def evaluate(root, run, cases, limits, config, binding, original, masked_adapter, masked_arm):
    verifier_path = root / "cache/lean-runtime"
    counts = defaultdict(list)

    def record(sample, arm, actor):
        sample.pop("supports")
        thought_cap, proof_cap = caps(sample, actor)
        row = {"id": sample["id"], "seed": sample["seed"], "thought_sampled": sample["thought_sampled"],
               "proof_sampled": len(sample["generation"]["suffix_token_ids"]), "thought_cap": thought_cap,
               "proof_cap": proof_cap, "verdict": sample["verdict"]["status"]}
        counts[arm].append(row)
        write_row(run / "capacity-episodes.jsonl", {"arm": arm, **sample, "counts": row})
        print(json.dumps({"arm": arm, **row}), flush=True)

    with verify.Verifier(verifier_path, run / "lean") as verifier:
        for candidate in (original, masked_adapter):
            if candidate is None:
                continue
            actor = Generator(ACTOR, binding["actor_revision"], adapter=candidate)
            try:
                for case in cases:
                    for seed in config["seeds"]:
                        default = episode(actor, verifier, case, seed, limits)
                        if candidate == masked_adapter:
                            record(default, masked_arm, actor)
                            continue
                        thought_cap, proof_cap = caps(default, actor)
                        record(default, "ordinary", actor)
                        for arm, active, key, ceiling in (
                            ("longer_thinking", thought_cap, "reasoning_tokens", config["extended_thinking_tokens"]),
                            ("longer_proof", proof_cap, "suffix_tokens", config["extended_proof_tokens"]),
                        ):
                            if active:
                                extended = episode(actor, verifier, case, seed, {**limits, key: ceiling})
                                check_shared_prefix(default, extended, arm)
                                record(extended, arm, actor)
                        prompt = problem_prompt(case["statement"])
                        if "Think briefly, then output" not in prompt:
                            raise ValueError("The original short-planning instruction changed")
                        special = prompt.replace("Think briefly, then output", config["planning_prompt"], 1)
                        record(episode(actor, verifier, case, seed, limits, prompt=special), "structured_prompt", actor)
            finally:
                actor.close()
    save(run / "eval-summary.json", dict(counts))


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--skip-fit", action="store_true")
    modes.add_argument("--closure-only", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    run = root / "dev-qwen-capacity-20261203-a"
    previous = None
    if args.skip_fit:
        run = root / "dev-qwen-ceilings-20261203-a"
    elif args.closure_only:
        previous = digest_file(run / "capacity-episodes.jsonl")
        run = root / "dev-qwen-closure-mask-20261203-a"
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["qwen_generation_capacity"]
    binding = json.loads((root / "train-anchors-20261203-a/run-config.json").read_text())
    former = root / "sft-20261203-a/adapter"
    if digest_file(former / "adapter_model.safetensors") != binding["adapter_sha256"]:
        raise ValueError("The original Qwen SFT adapter changed")
    _, dev = stable_problems(root)
    cases = [{**dev[item], "prefix": ""} for item in config["ids"]]
    if len({case["group"] for case in cases}) != len(cases):
        raise ValueError("The development cases must represent distinct theorem groups")
    limits = {**protocol["student_policy_rl"], "reasoning_tokens": config["ordinary_thinking_tokens"],
              "suffix_tokens": config["ordinary_proof_tokens"]}
    verify.HEADER += "set_option autoImplicit false\n"
    run.mkdir()
    save(run / "run-config.json", {"protocol": config, "limits": limits, "actor": binding,
         "skip_fit": args.skip_fit, "closure_only": args.closure_only, "prior_capacity_episodes_sha256": previous,
         "slurm_job": os.environ["SLURM_JOB_ID"]})
    masked_adapter = None if args.skip_fit else masked_sft(root, run, protocol, binding, args.closure_only)
    masked_arm = "closure_only_sft" if args.closure_only else "proof_only_sft"
    evaluate(root, run, cases, limits, config, binding, None if args.closure_only else former, masked_adapter, masked_arm)


if __name__ == "__main__":
    main()
