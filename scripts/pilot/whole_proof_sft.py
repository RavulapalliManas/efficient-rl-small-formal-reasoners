"""Prepare, fit, and check the shared Qwen whole-proof SFT checkpoint on B200."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from grader_pilot import (
    ACTOR, Generator, capture, extract_body, problem_prompt, read_rows,
    stable_problems, stored_body, verified_candidate, write_row,
)


CONCEPTS = ("GCD and coprimality", "Congruences", "Divisibility")
BLOCK = re.compile(r"\s*(?:use|refine|have|suffices|obtain|induction|cases|calc)\b")


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seed_order(seed, item):
    return hashlib.sha256(f"{seed}:{item}".encode()).hexdigest()


def save(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def frozen_train(root, catalogue, expected):
    split = root.parent / "exp031/exp031_splits_v4"
    manifest = json.loads((split / "manifest.json").read_text())
    digest = hashlib.sha256()
    train = {}
    with gzip.open(split / "train.jsonl.gz", "rb") as handle:
        for line in handle:
            digest.update(line)
            problem = json.loads(line)
            if problem["id"] in train:
                raise ValueError(f"Duplicate TRAIN id: {problem['id']}")
            train[problem["id"]] = problem
    if digest.hexdigest() != manifest["sha256"]["train.jsonl"] or len(train) != manifest["counts"]["train"]:
        raise ValueError("Frozen TRAIN data differs from its V4 manifest")
    _, dev = stable_problems(root)
    if set(train) & set(dev) or {r["group"] for r in train.values()} & {r["group"] for r in dev.values()}:
        raise ValueError("TRAIN overlaps DEV by id or group")
    if digest_file(catalogue) != expected:
        raise ValueError("TRAIN catalogue digest differs from the pinned source")
    with catalogue.open(newline="") as handle:
        entries = list(csv.DictReader(handle))
    if len(entries) != len(train) or {r["id"] for r in entries} != set(train) or any(r["split"] != "train" for r in entries):
        raise ValueError("TRAIN catalogue and release membership disagree")
    return train, entries, digest.hexdigest()


def bands(entries):
    pools = {concept: [] for concept in CONCEPTS}
    for entry in entries:
        tags = {tag.strip() for tag in entry["topic_tags"].split("|")}
        concept = next((tag for tag in CONCEPTS if tag in tags), None)
        if concept and entry["shortest_proof_tokens"] and entry["shortest_proof_id"]:
            pools[concept].append(entry)
    for concept, rows in pools.items():
        rows.sort(key=lambda row: (int(row["shortest_proof_tokens"]), row["id"]))
        third = len(rows) // 3
        yield concept, "short", rows[:third]
        yield concept, "middle", rows[third:2 * third]
        yield concept, "long", rows[2 * third:]


def freeze_followup_panel(root, run, seed):
    original, dev = stable_problems(root)
    catalogue = root / "graph-v1/dev-catalogue-v4.csv"
    if digest_file(catalogue) != original["source_digests"]["dev.csv"]:
        raise ValueError("DEV catalogue digest differs from the frozen panel inputs")
    with catalogue.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if set(dev) != {row["id"] for row in rows} or any(row["split"] != "dev" for row in rows):
        raise ValueError("DEV catalogue and release membership disagree")
    used = {dev[row["id"]]["group"] for row in original["problems"]}
    longs, shorts = {}, {}
    for concept in CONCEPTS:
        candidates = [row for row in rows if row["shortest_proof_tokens"] and dev[row["id"]]["group"] not in used
                      and next((tag for tag in CONCEPTS if tag in {s.strip() for s in row["topic_tags"].split("|")}), None) == concept]
        candidates.sort(key=lambda row: seed_order(seed + 2, row["id"]))
        long = [row for row in candidates if int(row["shortest_proof_tokens"]) >= original["selection"]["long_min_reference_tokens"]]
        short = [row for row in candidates if int(row["shortest_proof_tokens"]) <= original["selection"]["short_max_reference_tokens"]]
        chosen = []
        for options, count in ((long, 3), (short, 1)):
            group = []
            for row in options:
                problem = dev[row["id"]]
                if problem["group"] not in used:
                    group.append(row["id"])
                    used.add(problem["group"])
                if len(group) == count:
                    break
            chosen.append(group)
        longs[concept], shorts[concept] = chosen
    long_ids = [item for rank in range(3) for concept in CONCEPTS for item in longs[concept][rank:rank + 1]]
    short_ids = [item for concept in CONCEPTS for item in shorts[concept]]
    save(run / "sft-followup-dev-panel.json", {"ordered_ids": long_ids + short_ids, "long_ids": long_ids,
         "short_ids": short_ids, "selection": "First three unused long and first unused short groups per concept in seed-hash order. Excludes the original 48-case DEV panel. No outcomes used.",
         "source_digests": original["source_digests"]})


def encode_training_example(tokenizer, statement, body):
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": problem_prompt(statement)}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    anchors = [line.strip() for line in body.splitlines() if BLOCK.match(line) and len(line.strip()) <= 140][:2]
    outline = "Lean proof plan: " + ("; ".join(anchors) if anchors else "Use the hypotheses to close the stated goal.")
    answer = outline + "\n</think>\n\n```lean\n" + body + "\n```"
    return prefix, tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]


def prepare(root, run, config, revision, catalogue, catalogue_sha, *, excluded_groups=frozenset(), freeze_dev=True):
    from transformers import AutoTokenizer
    import verify

    verify.HEADER += "set_option autoImplicit false\n"
    train, entries, train_sha = frozen_train(root, catalogue, catalogue_sha)
    if freeze_dev:
        freeze_followup_panel(root, run, config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(ACTOR, revision=revision, local_files_only=True)
    goals = config["examples_per_length_band"]
    output = run / "sft-train.jsonl"
    with output.open("x"):
        pass
    counts, screened = {}, Counter()
    groups = set()
    with verify.Verifier(root / "cache/lean-runtime", run / "sft-lean") as verifier:
        for concept, band, rows in bands(entries):
            cell = f"{concept}/{band}"
            counts[cell] = 0
            ordered = sorted(rows, key=lambda row: seed_order(config["seed"], row["id"]))
            for row in ordered[:config["screen_limit_per_cell"]]:
                if counts[cell] == goals[band]:
                    break
                item = train[row["id"]]
                if item["group"] in excluded_groups:
                    screened["frozen_reward_screen_group"] += 1
                    continue
                if item["group"] in groups:
                    screened["repeat_group"] += 1
                    continue
                proof = next(p for p in item["proofs"] if p["id"] == row["shortest_proof_id"])
                body = stored_body(proof["proof"])
                if not body.strip():
                    screened["missing_body"] += 1
                    continue
                prefix_tokens, target_tokens = encode_training_example(tokenizer, item["statement"], body)
                if len(prefix_tokens) + len(target_tokens) > config["train_context_tokens"]:
                    screened["context_cap"] += 1
                    continue
                verdict = verifier.check(item["statement"], body)
                screened[verdict["status"]] += 1
                write_row(run / "sft-replays.jsonl", {"id": item["id"], "proof_id": proof["id"],
                          "cell": cell, "status": verdict["status"], "seconds": verdict["wall_seconds"]})
                if verdict["status"] != "accepted":
                    continue
                write_row(output, {"id": item["id"], "group": item["group"], "concept": concept,
                          "band": band, "proof_id": proof["id"], "prefix_tokens": prefix_tokens,
                          "target_tokens": target_tokens})
                groups.add(item["group"])
                counts[cell] += 1
            print(cell, counts[cell], "/", goals[band], flush=True)
    summary = {"train_digest": train_sha, "catalogue_digest": catalogue_sha, "train_problems": len(train),
               "selected_groups": len(groups), "counts": counts, "screened": dict(screened),
               "sha256": digest_file(output), "slurm_job": os.environ["SLURM_JOB_ID"]}
    save(run / "sft-input-receipt.json", summary)
    if len(groups) != len(CONCEPTS) * sum(goals.values()):
        raise ValueError("SFT did not fill the frozen concept and length quotas")


def checked_sft_rows(run, config):
    data = run / "sft-train.jsonl"
    receipt = json.loads((run / "sft-input-receipt.json").read_text())
    if digest_file(data) != receipt["sha256"]:
        raise ValueError("Prepared SFT file changed")
    rows = sorted(read_rows(data), key=lambda row: seed_order(config["seed"] + 1, row["id"]))
    expected = len(CONCEPTS) * sum(config["examples_per_length_band"].values())
    if len(rows) != expected or len({row["group"] for row in rows}) != expected:
        raise ValueError("SFT requires the complete frozen cohort")
    if len(rows) % config["grad_accum"]:
        raise ValueError("The SFT cohort must fit full gradient accumulation batches")
    return rows, receipt


def train(run, config, revision):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    rows, receipt = checked_sft_rows(run, config)
    torch.manual_seed(config["seed"])
    model = Qwen3_5ForConditionalGeneration.from_pretrained(ACTOR, revision=revision, local_files_only=True,
                                                             dtype=torch.bfloat16).to("cuda")
    targets = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)
               and ".language_model.layers." in name and name.rsplit(".", 1)[-1] in {"q_proj", "v_proj", "in_proj_qkv", "out_proj"}]
    fit_adapter(run, config, revision, model, targets, rows, receipt)


def fit_adapter(run, config, revision, model, targets, rows, receipt):
    import torch
    from peft import LoraConfig, get_peft_model

    if not targets:
        raise ValueError("No language attention projections matched")
    accumulation = config["grad_accum"]
    model = get_peft_model(model, LoraConfig(r=config["lora_rank"], lora_alpha=config["lora_alpha"], target_modules=targets))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    with (run / "sft-loss.jsonl").open("x"):
        pass
    started = time.monotonic()
    used_tokens = target_count = 0
    loss_sum = 0.0
    for i, row in enumerate(rows, 1):
        prefix, target = row["prefix_tokens"], row["target_tokens"]
        tokens = torch.tensor([prefix + target], device="cuda")
        labels = tokens.clone()
        labels[:, :len(prefix)] = -100
        masked_target = row.get("masked_target_index")
        if masked_target is not None:
            if not 0 <= masked_target < len(target) or len(target) < 2:
                raise ValueError(f"Invalid single-token supervision mask at {row['id']}")
            labels[:, len(prefix) + masked_target] = -100
        loss = model(input_ids=tokens, labels=labels, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite SFT loss at {row['id']}")
        (loss / accumulation).backward()
        used_tokens += len(prefix) + len(target)
        target_count += len(target) - (masked_target is not None)
        loss_sum += loss.item()
        if i % accumulation == 0:
            gradient = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            if not torch.isfinite(gradient):
                raise RuntimeError(f"Non-finite SFT gradient at {row['id']}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            result = {"step": i // accumulation, "examples": i, "loss": loss_sum / accumulation,
                      "grad_norm": gradient.item(), "tokens": used_tokens, "target_tokens": target_count}
            write_row(run / "sft-loss.jsonl", result)
            loss_sum = 0.0
            if result["step"] % 4 == 0:
                print(json.dumps(result), flush=True)
    model.save_pretrained(run / "adapter")
    summary = {"revision": revision, "rows": len(rows), "optimizer_steps": len(rows) // accumulation,
               "tokens": used_tokens, "target_tokens": target_count, "targets": targets,
               "trainable_parameters": sum(p.numel() for p in parameters), "seconds": time.monotonic() - started,
               "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(), "slurm_job": os.environ["SLURM_JOB_ID"],
               "sft_input_sha256": receipt["sha256"]}
    save(run / "sft-summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "targets"}), flush=True)


def evaluate(root, run, limits, revision, use_adapter):
    from verify import Verifier

    path = run / ("sft-eval.jsonl" if use_adapter else "base-eval.jsonl")
    with path.open("x"):
        pass
    _, dev = stable_problems(root)
    ids = limits["ordered_ids"][:3] + [i for i in limits["ordered_ids"] if i not in limits["long_ids"]][:3]
    actor = Generator(ACTOR, revision, adapter=run / "adapter" if use_adapter else None)
    try:
        with Verifier(root / "cache/lean-runtime", run / path.stem) as verifier:
            for offset in range(0, len(ids), 2):
                batch = ids[offset:offset + 2]
                prompts = [problem_prompt(dev[i]["statement"]) for i in batch]
                generated = actor.generate_whole_proofs(prompts, {**limits, "force_lean_fence": True}, 2411 + offset)
                for item, generation in zip(batch, generated):
                    statement = dev[item]["statement"]
                    body = extract_body(generation["text"], statement)
                    # The fence is fixed by the decoder. Record whether the output entered Lean successfully.
                    result = verified_candidate(verifier, statement, body)
                    write_row(path, {"id": item, "statement": statement, "generation": generation,
                                     "body": body, "verdict": result})
                    print(item, result["status"], generation["new_tokens"], flush=True)
    finally:
        actor.close()


def recount_evaluation(run, limits):
    expected = limits["ordered_ids"][:3] + [i for i in limits["ordered_ids"] if i not in limits["long_ids"]][:3]
    base = read_rows(run / "base-eval.jsonl")
    sft = read_rows(run / "sft-eval.jsonl")
    if [row["id"] for row in base] != expected or [row["id"] for row in sft] != expected:
        raise ValueError("Evaluation rows differ from the frozen paired panel")
    pairs = []
    for before, after in zip(base, sft):
        a, b = (row["generation"] for row in (before, after))
        if before["statement"] != after["statement"] or any(a[k] != b[k] for k in ("prompt", "prompt_tokens", "seed")):
            raise ValueError(f"Generation inputs differ on {before['id']}")
        for generation in (a, b):
            thought, proof = generation["thought_tokens"], generation["proof_tokens"]
            if (not 0 <= thought <= limits["thinking_tokens_including_closure"] or
                    not 0 <= proof <= limits["lean_tokens_including_eos"] or
                    thought + proof != generation["new_tokens"] or
                    thought + proof != len(generation["token_ids"])):
                raise ValueError(f"Output exceeds the frozen token accounting on {before['id']}")
        pairs.append({"id": before["id"], "long": before["id"] in limits["long_ids"],
                      "base": before["verdict"]["status"], "sft": after["verdict"]["status"],
                      "base_reasoning_tokens": a["thought_tokens"], "sft_reasoning_tokens": b["thought_tokens"],
                      "base_proof_tokens": a["proof_tokens"], "sft_proof_tokens": b["proof_tokens"],
                      "base_capped": a["cap"], "sft_capped": b["cap"]})
    report = {"cases": len(pairs), "long_cases": sum(row["long"] for row in pairs),
              "outcomes": {arm: dict(Counter(row[arm] for row in pairs)) for arm in ("base", "sft")},
              "long_outcomes": {arm: dict(Counter(row[arm] for row in pairs if row["long"])) for arm in ("base", "sft")},
              "pairs": pairs}
    save(run / "sft-paired-recount.json", report)
    print(json.dumps(report), flush=True)


def capture_fresh(root, run, sft_run, protocol, revision):
    import verify

    verify.HEADER += "set_option autoImplicit false\n"
    panel = json.loads((sft_run / "sft-followup-dev-panel.json").read_text())
    manifest, dev = stable_problems(root)
    if panel["source_digests"] != manifest["source_digests"]:
        raise ValueError("The fresh DEV panel differs from the frozen release")
    previously_used = {dev[row["id"]]["group"] for row in manifest["problems"]}
    groups = [dev[item]["group"] for item in panel["ordered_ids"]]
    if len(groups) != len(set(groups)) or previously_used.intersection(groups):
        raise ValueError("The fresh DEV panel contains a repeated or previously used group")

    limits = {**protocol["graph_pilot"], "ordered_ids": panel["ordered_ids"], "long_ids": panel["long_ids"],
              "attempts": len(groups), "force_lean_fence": True, "require_valid_prefix": True}
    adapter = sft_run / "adapter"
    adapter_files = ("adapter_model.safetensors", "adapter_config.json")
    binding = {"base_revision": revision, "adapter": str(adapter.relative_to(root)),
               "sha256": {name: digest_file(adapter / name) for name in adapter_files}, "auto_implicit": False}
    run.mkdir()
    save(run / "protocol.json", {**protocol, "graph_pilot": limits})
    save(run / "model-revisions.json", json.loads((sft_run / "model-revisions.json").read_text()))
    save(run / "actor-binding.json", binding)
    with verify.Verifier(root / "cache/lean-runtime", run / "verify_logs") as verifier:
        capture(root, run, verifier, revision, graph=limits, adapter=adapter)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Whole-proof SFT runs inside B200 Slurm")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "train", "eval-base", "eval-sft", "recount-evaluation", "capture-fresh"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--sft-run", type=Path)
    args = parser.parse_args()
    root, run = args.root, args.run
    sys.path.insert(0, str(root / "lean"))
    if args.stage == "capture-fresh" and args.sft_run is None:
        parser.error("Fresh capture requires the training run")
    sft_run = args.sft_run if args.stage == "capture-fresh" else run
    protocol = json.loads((sft_run / "protocol.json").read_text())
    config = protocol["whole_proof_sft"]
    revision = json.loads((sft_run / "model-revisions.json").read_text())[ACTOR]
    if args.stage == "prepare":
        catalogue = root / "graph-v1/train-catalogue-v4.csv"
        expected = (root / "graph-v1/train-catalogue-v4.sha256").read_text().split()[0]
        prepare(root, run, config, revision, catalogue, expected)
    elif args.stage == "train":
        train(run, config, revision)
    elif args.stage == "recount-evaluation":
        recount_evaluation(run, protocol["graph_pilot"])
    elif args.stage == "capture-fresh":
        capture_fresh(root, run, sft_run, protocol, revision)
    else:
        evaluate(root, run, protocol["graph_pilot"], revision, args.stage == "eval-sft")


if __name__ == "__main__":
    main()
