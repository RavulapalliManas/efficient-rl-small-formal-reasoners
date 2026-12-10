"""Compare verified continuation values after student blocks with a common origin."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from collect_progress import complete_body, decision
from grader_pilot import (ACTOR, TEACHER, Generator, completed_reasoning_context, read_rows, split_thought,
                          verified_candidate, write_row)
from reward_viability import FENCE
from student_policy_rl import LEAN_RUNTIME_FAILURES, ouro_policy, sample_segment
import verify
from whole_proof_sft import digest_file, save


def bounded_branch_budget(fence_ids, prefix_ids, total):
    if prefix_ids[:len(fence_ids)] != fence_ids:
        raise ValueError("A recovered code block does not begin with the exact frozen fence")
    budget = total - (len(prefix_ids) - len(fence_ids))
    if budget < 1:
        raise ValueError("A proof branch consumed its shared token budget")
    return budget


def append_code(actor, verifier, case, context, fence, prefix, total, seed, decoder):
    budget = bounded_branch_budget(fence, prefix, total)
    eos = actor._eos_ids()
    tail, _ = sample_segment(actor, context + prefix, eos, budget, seed, decoder, record_supports=False)
    visible = tail[:-1] if tail[-1] in eos else tail
    text = "</think>" + actor.tokenizer.decode(prefix + visible, skip_special_tokens=False)
    prefix_text = actor.tokenizer.decode(prefix, skip_special_tokens=False)
    if not text.startswith("</think>" + prefix_text):
        raise ValueError("A completion changed the fixed upstream code")
    verdict = verified_candidate(verifier, case["statement"], complete_body(text))
    return {"verdict": verdict, "generation": {"prefix_token_ids": prefix, "suffix_token_ids": tail,
                                                "text": text, "budget": budget, "seed": seed}}


def open_choices(actor, verifier, out, case, origin, config, decoder):
    fence = origin["generation"]["prefix_token_ids"]
    if actor.tokenizer.decode(fence, skip_special_tokens=False) != FENCE:
        raise ValueError("The archived student proof did not start from an empty Lean fence")
    choices = {}
    for seed in config["proposal_seeds"]:
        row = append_code(actor, verifier, case, origin["context_ids"], fence, fence,
                          config["proof_budget_after_fence"], seed, decoder)
        choice = decision(actor.tokenizer, row, config["maximum_decision_tokens"], include_headings=False)
        state = None
        if choice is not None:
            candidate = complete_body("</think>" + choice["text"])
            state = verifier.state(case["statement"], candidate)
            if state["status"] in LEAN_RUNTIME_FAILURES:
                raise RuntimeError("Lean infrastructure did not check the student block")
            if state["status"] == "state":
                choices.setdefault(candidate.strip(), choice)
        write_row(out / "proposals.jsonl", {"id": case["id"], "archived_plan_seed": origin["seed"],
                  "context_ids": origin["context_ids"], "choice": choice, "lean_state": state, **row})
        if len(choices) >= 2:
            return list(choices.values())
    return []


def measure_branches(actor, verifier, path, case, context, fence, branches, config, decoder):
    counts = {}
    for index, prefix in enumerate(branches):
        verdicts = Counter()
        for seed in config["continuation_seeds"]:
            row = append_code(actor, verifier, case, context, fence, prefix, config["proof_budget_after_fence"], seed, decoder)
            verdicts[row["verdict"]["status"]] += 1
            write_row(path, {"id": case["id"], "branch": index, "context_ids": context, "fence_ids": fence, **row})
        counts[str(index)] = dict(verdicts)
    return counts


def pick_origin(tokenizer, episodes, case, seeds):
    closure = tokenizer.encode("</think>", add_special_tokens=False)
    if len(closure) != 1:
        raise ValueError("Expected the archived single-token thinking boundary")
    for seed in seeds:
        row = episodes[case["id"], seed]
        if row["context_ids"][-1:] == closure and row["generation"]["prefix_token_ids"]:
            return row
    return None


def archive(root, config, model):
    baseline = root / "train-unassisted-curriculum-20261204-d"
    panel_path = baseline / "cases.json"
    recount = root / f"run-{config['source_job']}.curriculum-recount.jsonl"
    prior, = read_rows(recount)
    prior = prior["curriculum_reward_screen"]
    episode_path = baseline / model / "episodes.jsonl"
    receipt = json.loads((episode_path.parent / "run-config.json").read_text())
    if (digest_file(episode_path) != prior["actors"][model]["episodes_sha256"]
            or digest_file(panel_path) != prior["cases_sha256"] or receipt["cases_sha256"] != prior["cases_sha256"]
            or int(receipt["slurm_job"]) != config["source_job"]):
        raise ValueError("The archived actor and theorem panel do not agree with their independent recount")
    panel = json.loads(panel_path.read_text())
    sampled = read_rows(episode_path)
    table = {(r["id"], r["seed"]): r for r in sampled}
    if len(table) != len(sampled):
        raise ValueError("Duplicate student rollout in the frozen frame")
    return receipt, panel, table


def collect(root, out, protocol, config, model):
    receipt, panel, episodes = archive(root, config, model)
    qwen_sft = root / "sft-expanded-20261203-a"
    if model == "qwen":
        adapter = qwen_sft / "adapter"
        if digest_file(adapter / "adapter_model.safetensors") != receipt["actor"]["adapter_sha256"]:
            raise ValueError("The student adapter changed after the curriculum screen")
        actor = Generator(ACTOR, receipt["actor"]["actor_revision"], adapter=adapter)
    else:
        initial = root / "ouro-sft-expanded-20261203-a/adapter"
        binding, load_actor = ouro_policy(root, protocol, initial, qwen_sft=qwen_sft)
        if binding != receipt["actor"]:
            raise ValueError("The Ouro policy changed after the curriculum screen")
        actor = load_actor(initial)
    directory = out / model
    directory.mkdir()
    save(directory / "run-config.json", {"actor": receipt["actor"], "decoder": receipt["limits"],
         "cases_sha256": receipt["cases_sha256"], "slurm_job": os.environ["SLURM_JOB_ID"]})
    selected = []
    try:
        with verify.Verifier(root / "cache/lean-runtime", directory / "lean") as verifier:
            for case in panel["cases"]:
                if case["band"] != config["solver_class"]:
                    continue
                record = {"case": case, "state": "missing_archived_thought"}
                origin = pick_origin(actor.tokenizer, episodes, case, panel["protocol"]["seeds"])
                if origin:
                    choices = open_choices(actor, verifier, directory, case, origin, config, receipt["limits"])
                    record["state"] = "missing_distinct_open_blocks"
                    if choices:
                        context = origin["context_ids"]
                        thought_length = origin["thought_sampled"] + len(origin["forced_closure_positions"])
                        thought, _ = split_thought(actor.tokenizer.decode(context[-thought_length:], skip_special_tokens=False))
                        fence = origin["generation"]["prefix_token_ids"]
                        record.update(state="paired", plan_seed=origin["seed"], prompt=origin["prompt"], thought=thought,
                                      context_ids=context, fence_ids=fence, branches=choices)
                        record["student"] = measure_branches(actor, verifier, directory / "student.jsonl", case, context, fence,
                            [choice["prefix_ids"] for choice in choices], config, receipt["limits"])
                selected.append(record)
                print(json.dumps({"model": model, "id": case["id"], "state": record["state"]}), flush=True)
    finally:
        actor.close()
    save(directory / "pairs.json", selected)


def teacher_measure(root, out, config):
    revision = json.loads((root / "model-revisions.json").read_text())[TEACHER]
    teacher = Generator(TEACHER, revision)
    save(out / "teacher-receipt.json", {"revision": revision, "source_job": config["source_job"],
         "pair_files_sha256": {model: digest_file(out / model / "pairs.json") for model in ("qwen", "ouro")}})
    results = {}
    try:
        with verify.Verifier(root / "cache/lean-runtime", out / "teacher-lean") as verifier:
            for model in ("qwen", "ouro"):
                directory = out / model
                receipt = json.loads((directory / "run-config.json").read_text())
                pairs = json.loads((directory / "pairs.json").read_text())
                results[model] = []
                for pair in pairs:
                    if pair["state"] != "paired":
                        continue
                    context = completed_reasoning_context(teacher.tokenizer, pair["prompt"], pair["thought"])
                    fence = teacher.tokenizer.encode(FENCE, add_special_tokens=False)
                    branches = [fence + teacher.tokenizer.encode(choice["text"].removeprefix(FENCE), add_special_tokens=False)
                                for choice in pair["branches"]]
                    if any(teacher.tokenizer.decode(prefix, skip_special_tokens=False) != choice["text"]
                           for prefix, choice in zip(branches, pair["branches"], strict=True)):
                        raise ValueError("Teacher retokenization changed the student code")
                    value = measure_branches(teacher, verifier, directory / "teacher.jsonl", pair["case"], context,
                                             fence, branches, config, receipt["decoder"])
                    results[model].append({"id": pair["case"]["id"], "teacher": value, "student": pair["student"]})
                    print(json.dumps({"model": model, **results[model][-1]}), flush=True)
    finally:
        teacher.close()
    save(out / "summary.json", results)


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("qwen", "ouro", "teacher"))
    stage = parser.parse_args().stage
    root = Path.cwd()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    config = protocol["shared_state_teacher_calibration"]
    out = root / "train-shared-state-teacher-20261204-a"
    verify.HEADER += "set_option autoImplicit false\n"
    if stage == "teacher":
        teacher_measure(root, out, config)
    else:
        if stage == "qwen":
            out.mkdir()
            save(out / "run-config.json", {"protocol": config, "slurm_job": os.environ["SLURM_JOB_ID"]})
        collect(root, out, protocol, config, stage)
