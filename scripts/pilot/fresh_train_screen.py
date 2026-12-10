"""Screen fresh V4 TRAIN theorem groups for accepted and rejected whole proofs from each frozen SFT student.

prepare  Freeze the shared panel on CPU: replay each stored reference and record the solver-portfolio verdict.
screen   Sample one student on one concept. Stage A samples every panel group of that concept. Stage B samples
         fresh seeds on each group with an accepted stage A proof and on one matched group without one.
recount  Rebuild every count from the saved rows. Stop on a missing attempt or a repeated attempt.

Peak memory in screen: one model on one 23 GB B200 slice and one attempt of at most 8192 sampled tokens.
Jobs 2403 and 2425 ran the same two models with the same caps on that slice. Each attempt goes to disk before
the next attempt starts. Expected disk use: at most 35 kB for each attempt, below 60 MB for the full run.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from grader_pilot import read_rows, write_row
from whole_proof_sft import bands, digest_file, frozen_train, save, seed_order


SHARDS = {"gcd": "GCD and coprimality", "congruences": "Congruences", "divisibility": "Divisibility"}
MODELS = ("qwen", "ouro")
CONTROLS = (("nat_add_zero", "(n : ℕ) : n + 0 = n", "solver_proved"),
            ("nat_mod_eq", "(m n : ℕ) (h : m % 3 = n % 3) : Nat.ModEq 3 m n", "solver_proved"),
            ("false_goal", ": False", "solver_unsolved"))
# The first ten heads come from recount_curriculum_failures.py. The last four are heads seen in jobs 2403 and 2425.
DIAGNOSTICS = ("PILOT_EXTRA_COMMAND", "unexpected token", "unknown tactic", "unknown identifier", "unknown constant",
               "invalid field", "invalid projection", "type mismatch", "application type mismatch", "unsolved goals",
               "tactic 'introN' failed", "tactic 'rewrite' failed", "omega could not prove the goal", "linarith failed")


def groups_in(value):
    """Yield each value stored under a "group" key at any depth of a JSON value."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "group":
                yield item
            else:
                yield from groups_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from groups_in(item)


def excluded_groups(root, sources):
    """Collect the theorem groups of each earlier SFT cohort, screen and anchor panel."""
    excluded, receipt = set(), {}
    for name in sources:
        path = root / name
        found = set(groups_in(read_rows(path) if path.suffix == ".jsonl" else json.loads(path.read_text())))
        if not found:
            raise ValueError(f"No theorem group in the exclusion source {name}")
        excluded |= found
        receipt[name] = {"sha256": digest_file(path), "groups": len(found)}
    return excluded, receipt


def select_panel(problems, cells, excluded, config, replay, classify, record):
    """Admit groups in seed-hash order. A group enters only if the pinned verifier accepts its stored reference."""
    cases, seen = [], set(excluded)
    for concept, band, pool in cells:
        admitted = screened = 0
        for entry in sorted(pool, key=lambda row: seed_order(config["selection_seed"], row["id"])):
            case = problems[entry["id"]]
            if case["group"] in seen:
                continue
            if admitted == config["groups_per_cell"] or screened == config["screen_limit_per_cell"]:
                break
            seen.add(case["group"])
            screened += 1
            proof = next(p for p in case["proofs"] if p["id"] == entry["shortest_proof_id"])
            reference = replay(case["statement"], proof["proof"])
            solver = classify(case["statement"]) if reference == "accepted" else None
            record({"id": case["id"], "group": case["group"], "concept": concept, "band": band,
                    "proof_id": proof["id"], "reference": reference, "solver": solver})
            if reference == "accepted":
                admitted += 1
                cases.append({"id": case["id"], "group": case["group"], "statement": case["statement"], "prefix": "",
                              "concept": concept, "band": band, "proof_id": proof["id"],
                              "reference_tokens": int(entry["shortest_proof_tokens"]), "solver": solver})
        if admitted != config["groups_per_cell"]:
            raise ValueError(f"The reference replay admitted {admitted} groups in {concept} / {band}")
    return cases


def prepare(root, run, config):
    import verify
    from grader_pilot import stored_body, verified_candidate
    from unassisted_train_reward_check import solver_verdict

    if any(verify.FORBIDDEN.search(tactic) for tactic in config["solver_tactics"]):
        raise ValueError("The solver portfolio holds a tactic that the pinned verifier forbids")
    catalogue = root / "graph-v1/train-catalogue-v4.csv"
    pinned = catalogue.with_suffix(".sha256").read_text().split()[0]
    problems, entries, split_digest = frozen_train(root, catalogue, pinned)
    excluded, receipt = excluded_groups(root, config["exclusion_sources"])
    run.mkdir()
    with verify.Verifier(root / "cache/lean-runtime", run / "screen-lean") as verifier:
        def classify(statement):
            outcome, tactics = solver_verdict(verifier, statement, config["solver_tactics"])
            return {"outcome": outcome, "tactics": tactics}

        def replay(statement, proof):
            status = verified_candidate(verifier, statement, stored_body(proof))["status"]
            if status in ("setup_error", "crash"):
                raise RuntimeError("Lean failed while it checked a stored reference")
            return status

        controls = {name: classify(statement) for name, statement, _ in CONTROLS}
        save(run / "solver-controls.json", controls)
        if any(controls[name]["outcome"] != outcome for name, _, outcome in CONTROLS):
            raise RuntimeError("The solver portfolio failed a known control")
        cases = select_panel(problems, bands(entries), excluded, config, replay, classify,
                             lambda row: write_row(run / "screen.jsonl", row))
    save(run / "cases.json", {"protocol": config, "split_sha256": split_digest, "catalogue_sha256": pinned,
                              "exclusion_artifacts": receipt, "excluded_groups": len(excluded),
                              "screen_sha256": digest_file(run / "screen.jsonl"), "cases": cases})
    print(json.dumps({"panel": {"groups": len(cases), "screened": len(read_rows(run / "screen.jsonl")),
                                "excluded_groups": len(excluded),
                                "solver": Counter(case["solver"]["outcome"] for case in cases),
                                "cases_sha256": digest_file(run / "cases.json")}}), flush=True)


def load_student(root, model, protocol, config):
    """Load a frozen SFT student. Stop if it differs from the policy that the last screen scored."""
    from grader_pilot import ACTOR, Generator
    from student_policy_rl import ouro_policy

    archived = json.loads((root / config["policy_receipts"] / model / "run-config.json").read_text())["actor"]
    qwen_sft = root / "sft-expanded-20261203-a"
    if model == "qwen":
        adapter = qwen_sft / "adapter"
        if digest_file(adapter / "adapter_model.safetensors") != archived["adapter_sha256"]:
            raise ValueError("The Qwen SFT adapter differs from the adapter that the last screen scored")
        return archived, Generator(ACTOR, archived["actor_revision"], adapter=adapter)
    adapter = root / "ouro-sft-expanded-20261203-a/adapter"
    binding, load = ouro_policy(root, protocol, adapter, qwen_sft=qwen_sft)
    if binding != archived:
        raise ValueError("The Ouro SFT policy differs from the policy that the last screen scored")
    return binding, load(adapter)


def sample_stage(path, stage, plan, seeds, sample, log):
    """Append one row for each (group, seed). Stop when Lean itself cannot start."""
    for role, case in plan:
        for seed in seeds:
            row = {**sample(case, seed), "stage": stage, "role": role, "concept": case["concept"], "band": case["band"]}
            write_row(path, row)
            log(json.dumps({"stage": stage, "role": role, "id": row["id"], "cell": [case["concept"], case["band"]],
                            "seed": seed, "verdict": row["verdict"]["status"], "thought_tokens": row["thought_sampled"],
                            "proof_tokens": len(row["generation"]["suffix_token_ids"]), "proof_cap": row["proof_cap_hit"]}))
            if row["verdict"]["status"] == "setup_error":
                raise RuntimeError("Lean did not start, so the remaining attempts cannot be scored")


def accepted_counts(rows):
    return Counter(row["id"] for row in rows if row["verdict"]["status"] == "accepted")


def replication_plan(cases, accepted, limit):
    """Pair each group that has an accepted stage A proof with the next group of its cell that has none."""
    cells = {}
    for case in cases:
        cells.setdefault((case["concept"], case["band"]), []).append(case)
    queues = [[case for case in members if accepted[case["id"]]] for members in cells.values()]
    hits = sum(map(len, queues))
    candidates = []
    while len(candidates) < limit and any(queues):
        for queue in queues:
            if queue and len(candidates) < limit:
                candidates.append(queue.pop(0))
    controls = []
    for case in candidates:
        used = {control["id"] for control in controls}
        match = next((other for other in cells[(case["concept"], case["band"])]
                      if not accepted[other["id"]] and other["id"] not in used), None)
        if match:
            controls.append(match)
    return {"candidates": [case["id"] for case in candidates], "controls": [case["id"] for case in controls],
            "candidates_dropped": hits - len(candidates), "candidates_without_control": len(candidates) - len(controls)}


def tally(rows):
    return {"attempts": len(rows), "verdicts": Counter(row["verdict"]["status"] for row in rows),
            "thought_caps": sum(bool(row["forced_closure_positions"]) for row in rows),
            "proof_caps": sum(bool(row["proof_cap_hit"]) for row in rows),
            "sampled_tokens": sum(row["thought_sampled"] + len(row["generation"]["suffix_token_ids"]) for row in rows),
            "generation_seconds": sum(row["generation_seconds"] for row in rows),
            "lean_calls": sum(row["verdict"].get("lean_calls", 0) for row in rows)}


def run_shard(out, cases, config, sample, log=print):
    stage_a, stage_b = out / "stage-a.jsonl", out / "stage-b.jsonl"
    sample_stage(stage_a, "a", [("panel", case) for case in cases], config["stage_a_seeds"], sample, log)
    rows_a = read_rows(stage_a)
    plan = replication_plan(cases, accepted_counts(rows_a), config["stage_b_candidates_per_shard"])
    save(out / "selection.json", {**plan, "stage_a_sha256": digest_file(stage_a)})
    by_id = {case["id"]: case for case in cases}
    replication = [(role, by_id[item]) for role in ("candidate", "control") for item in plan[role + "s"]]
    sample_stage(stage_b, "b", replication, config["stage_b_seeds"], sample, log)
    rows_b = read_rows(stage_b) if replication else []
    summary = {"groups": len(cases), "stage_a": tally(rows_a), "stage_b": tally(rows_b), "selection": plan,
               "stage_a_sha256": digest_file(stage_a), "stage_b_sha256": digest_file(stage_b) if replication else None}
    save(out / "summary.json", summary)
    return summary


def screen(root, run, model, shard, protocol, config):
    import verify
    from student_policy_rl import episode

    panel = json.loads((run / "cases.json").read_text())
    if panel["protocol"] != config:
        raise ValueError("The frozen panel was built under a different protocol entry")
    cases = [case for case in panel["cases"] if case["concept"] == SHARDS[shard]]
    limits = {**protocol["student_policy_rl"], "reasoning_tokens": config["thinking_tokens"],
              "suffix_tokens": config["proof_tokens"]}
    binding, actor = load_student(root, model, protocol, config)
    try:
        out = run / model / shard
        out.mkdir(parents=True)
        save(out / "run-config.json", {"actor": binding, "slurm_job": os.environ["SLURM_JOB_ID"], "shard": shard,
                                       "groups": len(cases), "cases_sha256": digest_file(run / "cases.json"),
                                       "limits": limits})
        with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
            def sample(case, seed):
                result = episode(actor, verifier, case, seed, limits)
                result.pop("supports")
                return result

            summary = run_shard(out, cases, config, sample, log=lambda line: print(line, flush=True))
        print(json.dumps({model: {shard: summary}}), flush=True)
    finally:
        actor.close()


def failure_kind(verdict):
    if verdict["status"] != "rejected":
        return verdict["status"]
    message = verdict.get("first_error") or ""
    return next((head for head in DIAGNOSTICS if message.startswith(head)), "other_lean_rejection")


def registered_rows(path, expected, label):
    rows = read_rows(path) if expected else []
    keys = [(row["id"], row["seed"]) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError(f"{label}: the saved attempts differ from the registered attempts")
    return rows


def rate(rows):
    return {"attempts": len(rows), "accepted": sum(row["verdict"]["status"] == "accepted" for row in rows)}


def student_report(cases, rows_a, rows_b, plans):
    statuses, replicated, any_status = {}, {}, {}
    for row in rows_a:
        statuses.setdefault(row["id"], []).append(row["verdict"]["status"])
    for row in rows_b:
        replicated.setdefault(row["id"], []).append(row["verdict"]["status"])
    for row in rows_a + rows_b:
        any_status.setdefault(row["id"], []).append(row["verdict"]["status"])
    cells, solver = {}, {}
    for case in cases:
        seen = statuses[case["id"]]
        for table, key in ((cells, f'{case["concept"]} / {case["band"]}'), (solver, case["solver"]["outcome"])):
            entry = table.setdefault(key, Counter())
            entry["groups"] += 1
            entry["attempts"] += len(seen)
            entry["accepted"] += seen.count("accepted")
            entry["groups_with_accepted"] += "accepted" in seen
            entry["mixed_groups"] += "accepted" in seen and "rejected" in seen
    candidates = {item for plan in plans for item in plan["candidates"]}
    controls = {item for plan in plans for item in plan["controls"]}
    accepted = [row for row in rows_a + rows_b if row["verdict"]["status"] == "accepted"]
    return {
        "groups": len(cases), "stage_a": tally(rows_a), "stage_b": tally(rows_b),
        "cells": cells, "solver_outcomes": solver,
        "stage_a_failure_kinds": Counter(failure_kind(row["verdict"]) for row in rows_a
                                         if row["verdict"]["status"] != "accepted"),
        "candidates": sorted(candidates), "controls": sorted(controls),
        "candidates_dropped": sum(plan["candidates_dropped"] for plan in plans),
        "stage_b_candidates": rate([row for row in rows_b if row["id"] in candidates]),
        "stage_b_controls": rate([row for row in rows_b if row["id"] in controls]),
        "usable_groups": sorted(item for item in candidates
                                if "accepted" in replicated[item] and "rejected" in any_status[item]),
        "longest_accepted_proof_tokens": max((len(row["generation"]["suffix_token_ids"]) for row in accepted), default=None),
        "longest_accepted_thought_tokens": max((row["thought_sampled"] for row in accepted), default=None),
    }


def recount(run, config):
    panel = json.loads((run / "cases.json").read_text())
    if panel["protocol"] != config:
        raise ValueError("The frozen panel was built under a different protocol entry")
    cases = panel["cases"]
    report = {"cases_sha256": digest_file(run / "cases.json"), "groups": len(cases),
              "distinct_groups": len({case["group"] for case in cases}),
              "groups_per_cell": Counter(f'{case["concept"]} / {case["band"]}' for case in cases),
              "solver_outcomes": Counter(case["solver"]["outcome"] for case in cases),
              "minimum_usable_groups": config["minimum_usable_groups"], "students": {}}
    for model in MODELS:
        complete, members, rows_a, rows_b, plans = [], [], [], [], []
        for shard, concept in SHARDS.items():
            out = run / model / shard
            if not (out / "summary.json").exists():
                continue
            part = [case for case in cases if case["concept"] == concept]
            stage_a = registered_rows(out / "stage-a.jsonl", {(case["id"], seed) for case in part
                                                              for seed in config["stage_a_seeds"]}, f"{model} {shard} stage A")
            plan = replication_plan(part, accepted_counts(stage_a), config["stage_b_candidates_per_shard"])
            stored = json.loads((out / "selection.json").read_text())
            if any(stored[key] != plan[key] for key in plan):
                raise ValueError(f"{model} {shard}: the stored stage B selection differs from the registered rule")
            stage_b = registered_rows(out / "stage-b.jsonl", {(item, seed) for item in plan["candidates"] + plan["controls"]
                                                              for seed in config["stage_b_seeds"]}, f"{model} {shard} stage B")
            complete.append(shard)
            members += part
            rows_a += stage_a
            rows_b += stage_b
            plans.append(plan)
        report["students"][model] = {"shards_complete": complete, **student_report(members, rows_a, rows_b, plans)}
    usable = [set(report["students"][model]["usable_groups"]) for model in MODELS]
    report["usable_for_both_students"] = sorted(usable[0] & usable[1])
    return report


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    sampler = commands.add_parser("screen")
    sampler.add_argument("model", choices=MODELS)
    sampler.add_argument("shard", choices=tuple(SHARDS))
    commands.add_parser("recount")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["fresh_train_screen"]
    run = root / config["run"]
    if args.command == "recount":
        print(json.dumps(recount(run, config), ensure_ascii=False), flush=True)
        return
    import verify
    verify.HEADER += "set_option autoImplicit false\n"
    if args.command == "prepare":
        prepare(root, run, config)
    else:
        screen(root, run, args.model, args.shard, protocol, config)


if __name__ == "__main__":
    main()
