"""Test whether a whole-proof reward contrast follows the plan or the code block."""

from collections import Counter
import argparse
import json
import os
from pathlib import Path

from transformers import AutoTokenizer

from collect_progress import complete_body
from grader_pilot import (ACTOR, TEACHER, Generator, completed_reasoning_context, read_rows, split_thought,
                          verified_candidate, write_row)
from ouro_dev import checkpoint
from reward_viability import FENCE
from unassisted_teacher_credit import policy_cases
import verify
from whole_proof_sft import digest_file, save


def choose_case(episodes, branches, groups, *, fixed_block=False):
    sample_by_key = {(row["id"], row["seed"]): row for row in episodes}
    for group in groups:
        if not group["contrast_on_open_states"]:
            continue
        item = group["id"]
        rows = [r for r in branches if r["id"] == item and r["lean_local"] == "state" and r["process"]["tokens"]]
        if len(rows) != 2 or rows[0]["process"]["score"] == rows[1]["process"]["score"]:
            raise ValueError("The branch rows do not support their recorded two-attempt contrast")
        ordered = sorted(rows, key=lambda row: row["process"]["score"])
        low, high = (row["process"]["choice"] for row in ordered)
        if (low["prefix_ids"] == high["prefix_ids"]) != fixed_block:
            continue
        samples = [sample_by_key[item, row["seed"]] for row in ordered]
        if (samples[0]["prompt"] != samples[1]["prompt"] or samples[0]["statement"] != samples[1]["statement"]
                or samples[0]["generation"]["prefix_token_ids"] != samples[1]["generation"]["prefix_token_ids"]):
            raise ValueError("The two arms do not share the same theorem, prompt and empty proof prefix")
        for sample, choice in zip(samples, (low, high), strict=True):
            generation = sample["generation"]
            action = generation["suffix_token_ids"][:len(choice["action_token_ids"])]
            if action != choice["action_token_ids"] or generation["prefix_token_ids"] + action != choice["prefix_ids"]:
                raise ValueError("A compared code block is not the original student output")
        choices = {"shared_block": low} if fixed_block else {"lower_archived_reward": low, "higher_archived_reward": high}
        archived = [{"seed": row["seed"], "before_value": row["process"]["before_value"],
                     "after_value": row["process"]["after_value"], "score": row["process"]["score"]} for row in ordered]
        return item, samples, choices, archived
    return None


def decode_plan(tokenizer, row):
    thought_length = row["thought_sampled"] + len(row["forced_closure_positions"])
    full = tokenizer.decode(row["context_ids"][-thought_length:], skip_special_tokens=False)
    if "</think>" not in full:
        raise ValueError("Missing the archived student thinking boundary")
    return split_thought(full)[0]


def measure(teacher, tokenizer, verifier, output, chosen, config):
    item, samples, choices, archived = chosen
    statement = samples[0]["statement"]
    prefix = tokenizer.decode(samples[0]["generation"]["prefix_token_ids"], skip_special_tokens=False)
    if prefix != FENCE:
        raise ValueError("The crossover must start from the original empty proof fence")
    arm_texts = {"empty": prefix}
    for arm, choice in choices.items():
        original = tokenizer.decode(choice["prefix_ids"], skip_special_tokens=False)
        if original != choice["text"] or not original.startswith(prefix):
            raise ValueError("A transplanted student block changed in decoding")
        if verifier.state(statement, complete_body("</think>" + original))["status"] != "state":
            raise ValueError("A registered executable student block did not replay")
        arm_texts[arm] = original
    contexts = {}
    for row in samples:
        thought = decode_plan(tokenizer, row)
        ids = completed_reasoning_context(teacher.tokenizer, row["prompt"], thought)
        contexts.setdefault(tuple(ids), []).append(row["seed"])
    fence_length = len(teacher.tokenizer.encode(prefix, add_special_tokens=False))
    summaries = []
    for context, plan_seeds in contexts.items():
        per_arm = {}
        for arm, text in arm_texts.items():
            ids = teacher.tokenizer.encode(text, add_special_tokens=False)
            consumed = len(ids) - fence_length
            budget = config["total_proof_tokens_after_fence"] - consumed
            if consumed < 0 or budget < 1 or teacher.tokenizer.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("Retokenization changed the exact code or exhausted its common budget")
            statuses = Counter()
            elapsed = 0.0
            for seed in config["seeds"]:
                roll, = teacher.generate_lean_suffixes(list(context), [text], budget, seed, proof_prefix_token_ids=[ids])
                if not roll["text"].startswith("</think>" + text):
                    raise ValueError("A continuation changed the transplanted Lean block")
                verdict = verified_candidate(verifier, statement, complete_body(roll["text"]))
                statuses[verdict["status"]] += 1
                elapsed += roll["batch_gpu_seconds"]
                write_row(output / "rollouts.jsonl", {"id": item, "plan_seeds": plan_seeds, "arm": arm, "seed": seed,
                          "context_token_ids": context, "student_prefix": text, "given_proof_tokens": consumed,
                          "suffix_budget": budget, "generation": roll, "verdict": verdict})
            per_arm[arm] = {"verdicts": statuses, "remaining_tokens": budget, "seconds": elapsed}
        record = {"id": item, "student_plan_seeds": plan_seeds, "arms": per_arm}
        summaries.append(record)
        print(json.dumps({"model": output.name, **record}), flush=True)
    return {"id": item, "contexts": summaries, "archived_reward_by_plan": archived,
            "rollouts_sha256": digest_file(output / "rollouts.jsonl")}


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-block", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["teacher_credit_fixed_block_plans" if args.fixed_block else "teacher_credit_crossover"]
    audit_file = root / f"run-{config['reference_job']}.unassisted-credit-recount.jsonl"
    audit, = read_rows(audit_file)
    audited = audit["unassisted_teacher_credit"]
    reference = root / "train-unassisted-teacher-credit-20261203-a"
    source_config = json.loads((reference / "run-config.json").read_text())
    if config["reference_job"] != int(source_config["job"]):
        raise ValueError("The teacher credit receipt belongs to another run")
    evaluation = root / "train-unassisted-reward-check-expanded-20261203-a"
    panel = evaluation / "cases.json"
    out = root / ("train-unassisted-fixed-block-plans-20261203-a" if args.fixed_block
                  else "train-unassisted-credit-crossover-20261203-a")
    out.mkdir()
    save(out / "run-config.json", {"job": os.environ["SLURM_JOB_ID"], "protocol": config,
                                  "measurement_sha256": digest_file(audit_file), "teacher_revision": source_config["teacher_revision"]})
    result = {}
    teacher = Generator(TEACHER, source_config["teacher_revision"])
    verify.HEADER += "set_option autoImplicit false\n"
    try:
        with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
            for model in ("qwen", "ouro"):
                if audited[model]["open_state_contrast"] == 0:
                    result[model] = {"status": "no_executable_pair_contrast"}
                    continue
                base, episodes = policy_cases(evaluation / model, panel, source_config["data"][model]["after"])
                branches = read_rows(reference / model / "branches.jsonl")
                groups = read_rows(reference / model / "groups.jsonl")
                if sum(row["contrast_on_open_states"] for row in groups) != audited[model]["open_state_contrast"]:
                    raise ValueError("Executable pair eligibility differs from the previous raw recount")
                chosen = choose_case(episodes, branches, groups, fixed_block=args.fixed_block)
                if chosen is None:
                    result[model] = {"status": "no_shared_executable_block_pair" if args.fixed_block else "no_distinct_executable_block_pair"}
                    continue
                if model == "qwen":
                    tokenizer = AutoTokenizer.from_pretrained(ACTOR, revision=base["actor"]["actor_revision"], local_files_only=True)
                else:
                    snapshot, receipt = checkpoint(root)
                    if receipt["revision"] != base["actor"]["actor_revision"]:
                        raise ValueError("The Ouro tokenizer differs from the sampled policy")
                    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
                output = out / model
                output.mkdir()
                result[model] = measure(teacher, tokenizer, verifier, output, chosen, config)
    finally:
        teacher.close()
    save(out / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
