"""Measure reward availability on the same untouched TRAIN problems for both SFT actors."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from grader_pilot import ACTOR, Generator, read_rows, stored_body, verified_candidate, write_row
from student_policy_rl import LEAN_RUNTIME_FAILURES, episode, ouro_policy
import verify
from whole_proof_sft import bands, digest_file, frozen_train, save, seed_order


def prepare(root, run, config):
    catalogue = root / "graph-v1/train-catalogue-v4.csv"
    expected = catalogue.with_suffix(".sha256").read_text().split()[0]
    problems, entries, split_digest = frozen_train(root, catalogue, expected)
    training = root / "sft-20261203-a"
    supervised = training / "sft-train.jsonl"
    receipt = json.loads((training / "sft-input-receipt.json").read_text())
    if digest_file(supervised) != receipt["sha256"]:
        raise ValueError("The shared SFT exclusion set changed")
    excluded = {r["group"] for r in read_rows(supervised)}
    anchor_digests = {}
    for previous in config["excluded_anchor_runs"]:
        manifest = root / previous / "anchor-manifest.json"
        excluded.update(r["group"] for r in json.loads(manifest.read_text())["cases"])
        anchor_digests[previous] = digest_file(manifest)
    cases = []
    with verify.Verifier(root / "cache/lean-runtime", run / "screen-lean") as verifier:
        for concept, band, pool in bands(entries):
            if band not in ("short", "middle"):
                continue
            options = [r for r in pool if problems[r["id"]]["group"] not in excluded]
            options.sort(key=lambda row: seed_order(config["selection_seed"], row["id"]))
            for entry in options[:config["screen_limit_per_cell"]]:
                case = problems[entry["id"]]
                proof = next(p for p in case["proofs"] if p["id"] == entry["shortest_proof_id"])
                verdict = verified_candidate(verifier, case["statement"], stored_body(proof["proof"]))
                write_row(run / "screen.jsonl", {"id": case["id"], "group": case["group"], "concept": concept,
                          "band": band, "proof_id": proof["id"], "verdict": verdict})
                if verdict["status"] == "accepted":
                    cases.append({"id": case["id"], "group": case["group"], "statement": case["statement"], "prefix": "",
                                  "concept": concept, "band": band, "reference_tokens": int(entry["shortest_proof_tokens"])})
                    excluded.add(case["group"])
                    break
    save(run / "cases.json", {"protocol": config, "split_sha256": split_digest, "catalogue_sha256": expected,
         "sft_rows_sha256": receipt["sha256"], "anchor_manifests_sha256": anchor_digests, "cases": cases})
    if len(cases) != 6:
        raise ValueError("The pre-generation reference screen did not fill all six TRAIN cells")


def solver_verdict(verifier, statement, tactics):
    results = {}
    for tactic in tactics:
        result = verifier.check(statement, tactic)
        status = result["status"]
        if status in LEAN_RUNTIME_FAILURES:
            raise RuntimeError("Lean infrastructure failed during the tactic screen")
        results[tactic] = status
        if status == "accepted":
            return "solver_proved", results
    return ("solver_unsolved" if set(results.values()) == {"rejected"} else "solver_unresolved"), results


def matched_curriculum(candidates, config):
    for index, candidate in enumerate(candidates):
        for previous in candidates[:index]:
            distance = abs(candidate["reference_tokens"] - previous["reference_tokens"])
            if candidate["band"] != previous["band"] and distance <= config["maximum_reference_token_difference"]:
                return sorted((previous, candidate), key=lambda row: row["band"])
    return []


def prepare_curriculum(root, run, config):
    if any(verify.FORBIDDEN.search(tactic) for tactic in config["solver_tactics"]):
        raise ValueError("The curriculum portfolio includes a tactic disallowed by the pinned verifier")
    catalogue = root / "graph-v1/train-catalogue-v4.csv"
    expected = catalogue.with_suffix(".sha256").read_text().split()[0]
    problems, entries, split_digest = frozen_train(root, catalogue, expected)
    exclusions = {}
    excluded = set()
    for name in ("sft-expanded-20261203-a", "ouro-sft-expanded-20261203-a"):
        path = root / name / "sft-train.jsonl"
        receipt = json.loads((path.parent / "sft-input-receipt.json").read_text())
        if digest_file(path) != receipt["sha256"]:
            raise ValueError("A curriculum exclusion source differs from its fitted cohort")
        excluded.update(row["group"] for row in read_rows(path))
        exclusions[str(path.relative_to(root))] = receipt["sha256"]
    for filename in ("train-unassisted-reward-check-20261203-a/cases.json", "train-anchors-20261203-a/anchor-manifest.json",
                     "train-anchors-20261203-b/anchor-manifest.json"):
        path = root / filename
        excluded.update(row["group"] for row in json.loads(path.read_text())["cases"])
        exclusions[filename] = digest_file(path)

    cases, screened = [], set(excluded)
    with verify.Verifier(root / "cache/lean-runtime", run / "screen-lean") as verifier:
        controls = {}
        for name, statement in (("nat_add_zero", "(n : ℕ) : n + 0 = n"),
                                ("nat_mod_eq", "(m n : ℕ) (h : m % 3 = n % 3) : Nat.ModEq 3 m n"),
                                ("false_goal", ": False")):
            outcome, tactics = solver_verdict(verifier, statement, config["solver_tactics"])
            controls[name] = {"outcome": outcome, "tactics": tactics}
        save(run / "solver-controls.json", controls)
        if (any(controls[name]["outcome"] != "solver_proved" for name in ("nat_add_zero", "nat_mod_eq"))
                or controls["false_goal"]["outcome"] != "solver_unsolved"):
            raise RuntimeError("The Lean curriculum screen failed a known control")
        for concept, band, pool in bands(entries):
            if band != "short":
                continue
            candidates = []
            attempts = 0
            for entry in sorted(pool, key=lambda row: seed_order(config["selection_seed"], row["id"])):
                case = problems[entry["id"]]
                if case["group"] in screened:
                    continue
                screened.add(case["group"])
                attempts += 1
                proof = next(p for p in case["proofs"] if p["id"] == entry["shortest_proof_id"])
                reference = verified_candidate(verifier, case["statement"], stored_body(proof["proof"]))
                if reference["status"] in LEAN_RUNTIME_FAILURES:
                    raise RuntimeError("Lean infrastructure failed while checking the curriculum reference")
                if reference["status"] == "accepted":
                    outcome, tactics = solver_verdict(verifier, case["statement"], config["solver_tactics"])
                else:
                    outcome, tactics = "reference_unverified", {}
                write_row(run / "screen.jsonl", {"id": case["id"], "group": case["group"], "concept": concept,
                          "outcome": outcome, "reference": reference["status"], "tactics": tactics})
                if outcome in ("solver_proved", "solver_unsolved"):
                    candidates.append({"id": case["id"], "group": case["group"], "statement": case["statement"], "prefix": "",
                                       "concept": concept, "band": outcome, "proof_id": proof["id"],
                                       "reference_tokens": int(entry["shortest_proof_tokens"])})
                    pair = matched_curriculum(candidates, config)
                    if pair:
                        cases.extend(pair)
                        break
                if attempts >= config["screen_limit_per_concept"]:
                    break
    if len(cases) != 6 or len({case["group"] for case in cases}) != 6:
        raise ValueError("The pre-generation solver screen did not fill all six matched TRAIN cells")
    save(run / "cases.json", {"protocol": config, "split_sha256": split_digest, "catalogue_sha256": expected,
                              "exclusion_artifacts": exclusions, "screen_sha256": digest_file(run / "screen.jsonl"), "cases": cases})


def probe_inference_trace(actor, verifier, out, archive, limits, spec):
    cases = json.loads(archive.read_text())["cases"]
    budget = {**limits, "reasoning_tokens": spec["thinking_tokens"], "suffix_tokens": spec["proof_tokens"]}
    warm_up = {**budget, "reasoning_tokens": 16, "suffix_tokens": 16}
    episode(actor, verifier, cases[0], spec["seeds"][0] - 1, warm_up)
    checks, elapsed = [], Counter()
    evidence = out / "inference-trace-probe.jsonl"
    for i, (case, seed) in enumerate(zip((cases[0], cases[-1]), spec["seeds"], strict=True)):
        paired = {}
        for trace in (True, False) if i == 0 else (False, True):
            result = episode(actor, verifier, case, seed, budget, record_supports=trace)
            elapsed[str(trace)] += result["generation_seconds"]
            support_count = len(result.pop("supports"))
            if support_count != (len(result["sampled_positions"]) if trace else 0):
                raise ValueError("Sampling recorded an unexpected number of support rows")
            paired[trace] = result
            write_row(evidence, {**result, "record_supports": trace, "support_count": support_count})
        check_fields = ("prompt", "sequence", "body", "context_ids", "sampled_positions", "forced_closure_positions", "generation")
        equal = all(paired[True][key] == paired[False][key] for key in check_fields)
        diagnostics = ("status", "first_error", "first_error_body_line", "axioms")
        same_lean = all(paired[True]["verdict"].get(key) == paired[False]["verdict"].get(key) for key in diagnostics)
        checks.append({"id": case["id"], "seed": seed, "tokens_identical": equal, "lean_agrees": same_lean})
    verified = all(row["tokens_identical"] and row["lean_agrees"] for row in checks)
    saving = 1 - elapsed["False"] / elapsed["True"]
    record_supports = not (verified and saving >= spec["minimum_relative_time_saving"])
    report = {"checks": checks, "elapsed_seconds": dict(elapsed), "relative_time_saving": saving,
              "record_supports": record_supports, "probe_rows_sha256": digest_file(evidence)}
    save(out / "inference-trace-probe.json", report)
    print(json.dumps({"inference_trace_probe": report}), flush=True)
    return record_supports, digest_file(out / "inference-trace-probe.json")


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("qwen", "ouro"))
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--expanded-sft", action="store_true")
    variants.add_argument("--lean-subgoal-sft", action="store_true")
    variants.add_argument("--curriculum-screen", action="store_true")
    args = parser.parse_args()
    model = args.model
    root = Path.cwd()
    original = root / "train-unassisted-reward-check-20261203-a"
    run = root / "train-unassisted-reward-check-expanded-20261203-a" if args.expanded_sft else original
    qwen_sft = root / ("sft-expanded-20261203-a" if args.expanded_sft else "sft-20261203-a")
    subgoal_sft = root / "sft-lean-subgoal-20261203-b"
    if args.lean_subgoal_sft:
        run = root / "train-unassisted-reward-check-lean-subgoal-20261203-a"
        qwen_sft = subgoal_sft / "qwen"
    if args.curriculum_screen:
        run = root / "train-unassisted-curriculum-20261204-d"
        qwen_sft = root / "sft-expanded-20261203-a"
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["curriculum_reward_screen" if args.curriculum_screen else "unassisted_train_reward_check"]
    limits = {**protocol["student_policy_rl"], "reasoning_tokens": config["thinking_tokens"],
              "suffix_tokens": config["proof_tokens"]}
    verify.HEADER += "set_option autoImplicit false\n"
    if model == "qwen":
        run.mkdir()
        initial = qwen_sft / "adapter"
        if args.curriculum_screen:
            prepare_curriculum(root, run, config)
            binding = json.loads((root / "train-unassisted-reward-check-expanded-20261203-a/qwen/run-config.json").read_text())["actor"]
        elif args.expanded_sft or args.lean_subgoal_sft:
            frozen_original = original / "cases.json"
            fit = json.loads((qwen_sft / "sft-summary.json").read_text())
            if args.lean_subgoal_sft:
                source = json.loads((subgoal_sft / "summary.json").read_text())
                panel_digest, groups = source["panel_sha256"], source["rows"]
                if source["rows_sha256"][model] != fit["sft_input_sha256"]:
                    raise ValueError("The Lean-subgoal adapter differs from the prepared SFT targets")
            else:
                source = json.loads((qwen_sft / "expanded-input-check.json").read_text())
                panel_digest, groups = source["reward_panel_sha256"], source["expanded_groups"]
            if (digest_file(frozen_original) != panel_digest
                    or digest_file(qwen_sft / "sft-train.jsonl") != fit["sft_input_sha256"]
                    or fit["rows"] != groups):
                raise ValueError("The expanded Qwen adapter is no longer bound to the frozen reward screen and training set")
            (run / "cases.json").write_bytes(frozen_original.read_bytes())
            binding = {"actor_revision": fit["revision"], "adapter_sha256": digest_file(initial / "adapter_model.safetensors"),
                       "sft_input_sha256": fit["sft_input_sha256"]}
        else:
            prepare(root, run, config)
            binding = json.loads((root / "train-anchors-20261203-a/run-config.json").read_text())
        if digest_file(initial / "adapter_model.safetensors") != binding["adapter_sha256"]:
            raise ValueError("The original Qwen SFT adapter changed")
        actor = Generator(ACTOR, binding["actor_revision"], adapter=initial)
    else:
        name = "ouro-sft-expanded-20261203-a" if args.expanded_sft or args.curriculum_screen else "ouro-sft-20261203-a"
        initial = root / name / "adapter"
        if args.lean_subgoal_sft:
            initial = subgoal_sft / "ouro/adapter"
            fit = json.loads((initial.parent / "sft-summary.json").read_text())
            source = json.loads((subgoal_sft / "summary.json").read_text())
            if source["rows_sha256"][model] != fit["sft_input_sha256"]:
                raise ValueError("The Lean-subgoal adapter differs from the prepared SFT targets")
        binding, load_actor = ouro_policy(root, protocol, initial, qwen_sft=qwen_sft)
        if args.curriculum_screen:
            original_ouro = root / "train-unassisted-reward-check-expanded-20261203-a/ouro/run-config.json"
            if binding != json.loads(original_ouro.read_text())["actor"]:
                raise ValueError("The curriculum screen changed the archived Ouro policy")
        actor = load_actor(initial)
    try:
        frozen = run / "cases.json"
        panel = json.loads(frozen.read_text())
        cases = panel["cases"]
        if args.lean_subgoal_sft and digest_file(frozen) != source["panel_sha256"]:
            raise ValueError("The original reward panel and Lean-subgoal preparation disagree")
        if panel["protocol"] != config or len({case["group"] for case in cases}) != 6 or any(c["prefix"] for c in cases):
            raise ValueError("The frozen whole-proof cohort differs from the registered comparison")
        out = run / model
        out.mkdir()
        verdicts = Counter()
        mixed_groups = thought_caps = proof_caps = 0
        seconds = 0.0
        with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
            receipt = {"actor": binding, "slurm_job": os.environ["SLURM_JOB_ID"], "cases_sha256": digest_file(frozen), "limits": limits}
            record_supports = True
            if args.curriculum_screen:
                record_supports, probe_sha = probe_inference_trace(actor, verifier, out, original / "cases.json", limits,
                                                                    config["inference_trace_probe"])
                receipt.update(recorded_sampling_supports=record_supports, inference_trace_probe_sha256=probe_sha)
            save(out / "run-config.json", receipt)
            for case in cases:
                statuses = []
                for seed in config["seeds"]:
                    result = episode(actor, verifier, case, seed, limits, record_supports=record_supports)
                    result.pop("supports")
                    tail = result["generation"]["suffix_token_ids"]
                    capped = len(tail) == config["proof_tokens"] and tail[-1] not in actor._eos_ids()
                    status = result["verdict"]["status"]
                    statuses.append(status)
                    verdicts[status] += 1
                    thought_caps += bool(result["forced_closure_positions"])
                    proof_caps += capped
                    seconds += result["generation_seconds"]
                    write_row(out / "episodes.jsonl", {**result, "proof_cap_hit": capped})
                    print(json.dumps({"model": model, "cell": [case["concept"], case["band"]], "seed": seed,
                                      "verdict": status, "proof_tokens": len(tail), "proof_cap": capped}), flush=True)
                if args.curriculum_screen:
                    mixed_groups += {"accepted", "rejected"} <= set(statuses)
                else:
                    mixed_groups += "accepted" in statuses and len(set(statuses)) > 1 and not set(statuses) & LEAN_RUNTIME_FAILURES
        summary = {"groups": len(cases), "verdicts": verdicts, "mixed_groups": mixed_groups,
                   "thought_caps": thought_caps, "proof_caps": proof_caps, "seconds": seconds,
                   "episodes_sha256": digest_file(out / "episodes.jsonl")}
        save(out / "summary.json", summary)
        print(json.dumps({model: summary}), flush=True)
    finally:
        actor.close()


if __name__ == "__main__":
    main()
