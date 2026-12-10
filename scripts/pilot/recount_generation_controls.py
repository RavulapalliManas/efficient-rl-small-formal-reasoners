"""Recount completed development comparisons without copying any source rows off B200."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def indexed(records, key, expected):
    result = {key(row): row for row in records}
    if len(records) != len(result) or set(result) != expected:
        raise ValueError("The paired comparison has missing, duplicated, or extra rows")
    return result


def recount_witness(root):
    run = root / "dev-20261203-witness-reasoning-a"
    replay = root / "witness-header-replay-2393"
    config = load(run / "run-config.json")
    expected = {(arm, seed) for arm in config["contexts"] for seed in config["protocol"]["seeds"]}
    outcomes = run / "outcomes.jsonl"
    original = indexed(rows(outcomes), lambda r: (r["arm"], r["generation"]["seed"]), expected)
    replay_path = replay / "replay.jsonl"
    revised = indexed(rows(replay_path), lambda r: (r["arm"], r["seed"]), expected)
    source = root / "dev-20261203-b/captures.jsonl"
    if digest(source) != config["source_sha256"]:
        raise ValueError("The historical source changed")
    statement = next(row["statement"] for row in rows(source) if row["id"] == config["id"])
    header = ("theorem pilot " + statement).split()
    original_verdicts, replay_verdicts, witness_verdicts = Counter(), Counter(), Counter()
    exact = 0
    for key, record in original.items():
        rescored = revised[key]
        start, separator, _ = (record["body"] or "").partition(":= by")
        exact_header = bool(separator) and start.split() == header
        if rescored["original_verdict"] != record["verdict"] or rescored["header_removed"] != exact_header:
            raise ValueError("The replay row does not match its original proof and header")
        exact += exact_header
        original_verdicts[record["verdict"]["status"]] += 1
        replay_verdicts[rescored["replayed_verdict"]["status"]] += 1
        witness_verdicts[rescored["witness_check"]["status"]] += 1
    scores = {}
    for arm, result in load(run / "candidate-scores.json").items():
        good, bad = (result["candidates"][name] for name in ("correct", "wrong"))
        first = next(i for i, (a, b) in enumerate(zip(good["tokens"], bad["tokens"])) if a != b)
        odds = good["first_divergent_token_log_probability"] - bad["first_divergent_token_log_probability"]
        if first != result["shared_candidate_tokens"] or odds != result["first_divergent_token_log_odds"]:
            raise ValueError("The reported witness scores disagree with the canonical candidate records")
        scores[arm] = odds
    outcome_digest = digest(outcomes)
    if outcome_digest != load(replay / "summary.json")["outcomes_sha256"]:
        raise ValueError("The replay was bound to another generation artifact")
    return {"runs": [2392, 2393], "pairs": len(expected), "exact_headers": exact,
            "original": original_verdicts, "replay": replay_verdicts, "witness_after_replay": witness_verdicts,
            "first_divergent_token_log_odds": scores, "generation_sha256": outcome_digest,
            "replay_sha256": digest(replay_path)}


def recount_ouro(root):
    run = root / "train-ouro-anchor-stop-20261203-a"
    run_config = load(run / "run-config.json")
    config = run_config["protocol"]
    arms = ("original", "continuation_prompt", "first_token_mask")
    expected = {(item, seed, arm) for item in config["cases"] for seed in config["seeds"] for arm in arms}
    episodes = run / "episodes.jsonl"
    table = indexed(rows(episodes), lambda r: (r["id"], r["seed"], r["arm"]), expected)
    manifest_path = root / run_config["limits"]["anchor_run"] / "anchor-manifest.json"
    if digest(manifest_path) != run_config["anchor_manifest_sha256"]:
        raise ValueError("The recorded Ouro anchor manifest changed")
    manifest = load(manifest_path)
    prefixes = {item["id"]: item["prefix"].rstrip() for item in manifest["cases"]}
    suppressed = {config["observed_fence_token"], config["observed_stop_token"]}
    result = {arm: {"verdict": Counter(), "suffix_length": Counter(), "code_added": 0, "ends_in_eos": 0} for arm in arms}
    for (item, seed, arm), row in table.items():
        tokens = row["generation"]["suffix_token_ids"]
        if arm == "first_token_mask":
            original = table[item, seed, "original"]
            original_input = original["context_ids"] + original["generation"]["prefix_token_ids"]
            masked_input = row["context_ids"] + row["generation"]["prefix_token_ids"]
            if original_input != masked_input or original["prompt"] != row["prompt"]:
                raise ValueError("The masked Ouro rollout changed the original token prefix")
            if not tokens or tokens[0] in suppressed:
                raise ValueError("The first-token intervention did not take effect")
        body = row["body"].rstrip()
        if not body.startswith(prefixes[item]):
            raise ValueError("The generated Lean changed its anchor")
        added = body != prefixes[item]
        if added != row["code_added"]:
            raise ValueError("Code-addition flag differs from the recorded Lean body")
        result[arm]["code_added"] += added
        result[arm]["verdict"][row["verdict"]["status"]] += 1
        result[arm]["suffix_length"][len(tokens)] += 1
        result[arm]["ends_in_eos"] += bool(tokens and tokens[-1] == config["observed_stop_token"])
    return {"run": 2393, "arms": result, "episodes_sha256": digest(episodes)}


def recount_qwen(root):
    previous = root / "dev-qwen-capacity-20261203-a/capacity-episodes.jsonl"
    run = root / "dev-qwen-closure-mask-20261203-a"
    episodes = run / "capacity-episodes.jsonl"
    config = load(run / "run-config.json")
    if digest(previous) != config["prior_capacity_episodes_sha256"]:
        raise ValueError("The previously recorded Qwen capacity comparison changed")
    def key(row):
        return row["id"], row["seed"]

    expected = {(item, seed) for item in config["protocol"]["ids"] for seed in config["protocol"]["seeds"]}
    baseline = indexed([r for r in rows(previous) if r["arm"] == "ordinary"], key, expected)
    masked = indexed(rows(episodes), key, expected)
    original = root / "sft-20261203-a/sft-train.jsonl"
    target = run / "closure-only-sft/sft-train.jsonl"
    masked_rows = rows(target)
    original_rows = rows(original)
    original_ids = {row["id"] for row in original_rows}
    if not original_ids or len(original_ids) != len(original_rows):
        raise ValueError("The original SFT cohort has missing or repeated IDs")
    masked_by_id = indexed(masked_rows, lambda row: row["id"], original_ids)
    receipt = load(target.parent / "sft-input-receipt.json")
    if receipt["original_rows_sha256"] != digest(original) or receipt["sha256"] != digest(target):
        raise ValueError("The SFT inputs changed after training")
    closing_tokens = set()
    for original_row in original_rows:
        adjusted = masked_by_id[original_row["id"]]
        index = adjusted.pop("masked_target_index")
        if original_row != adjusted or index < 0 or index >= len(adjusted["target_tokens"]):
            raise ValueError("The closure-only comparison modified more than its loss mask")
        closing_tokens.add(adjusted["target_tokens"][index])
    if len(closing_tokens) != 1:
        raise ValueError("A shared closing token was not masked")
    for pair, old in baseline.items():
        new = masked[pair]
        if old["prompt"] != new["prompt"] or old["statement"] != new["statement"]:
            raise ValueError("The closure-only evaluation modified its proof problem or prompt")
    result = {}
    for label, table in (("ordinary", baseline), ("closure_only", masked)):
        result[label] = {"attempts": len(table), "thought_median": median(r["thought_sampled"] for r in table.values()),
                         "thought_capped": sum(bool(r["forced_closure_positions"]) for r in table.values()),
                         "verdict": Counter(r["verdict"]["status"] for r in table.values())}
    return {"run": 2394, "arms": result, "masked_tokens": len(masked_rows), "episodes_sha256": digest(episodes)}


def recount_ouro_capacity(root):
    base_path = root / "ouro-dev-sft-20261203-a/rollouts.jsonl"
    run = root / "ouro-dev-sft-capacity-20261203-a"
    config = load(run / "run-config.json")
    if digest(base_path) != config["baseline_rows_sha256"]:
        raise ValueError("The baseline for the Ouro capacity comparison changed")
    selected = next(row for row in rows(base_path) if row["id"] == config["selected"])
    baseline = selected["generation"]
    item = selected["id"]
    extensions = indexed(rows(run / "rollouts.jsonl"), lambda row: (row["id"], row["phase"]),
                         {(item, phase) for phase in config["capped_phases"][item]})

    def repeated_fraction(generation):
        tokens = generation["token_ids"][generation["thought_tokens"]:]
        total = len(tokens) - 11
        if total <= 0:
            return None
        distinct = len({tuple(tokens[start:start + 12]) for start in range(total)})
        return (total - distinct) / total

    results = {}
    for (_, phase), row in extensions.items():
        extended = row["generation"]
        boundary = (baseline["thought_tokens"] - 1 if phase == "thinking_tokens_including_closure"
                    else len(baseline["token_ids"]))
        for field in ("prompt", "prompt_token_ids", "seed"):
            if baseline[field] != extended[field]:
                raise ValueError(f"Ouro capacity comparison changed {field}")
        if extended["token_ids"][:boundary] != baseline["token_ids"][:boundary]:
            raise ValueError("The longer Ouro run changed the generated prefix before the original cap")
        results[phase] = {"matched_generated_tokens": boundary, "proof_tokens": extended["proof_tokens"],
                          "proof_capped": extended["cap"], "verdict": row["verdict"]["status"],
                          "first_error_matches_baseline": (
                              row["verdict"].get("first_error") == selected["verdict"].get("first_error")
                              and row["verdict"].get("first_error_body_line") == selected["verdict"].get("first_error_body_line")),
                          "repeated_12_token_window_fraction": repeated_fraction(extended), "seconds": extended["batch_gpu_seconds"]}
    return {"run": int(config["slurm_job"]), "baseline_proof_tokens": baseline["proof_tokens"],
            "baseline_verdict": selected["verdict"]["status"], "baseline_seconds": baseline["batch_gpu_seconds"],
            "baseline_repeated_12_token_window_fraction": repeated_fraction(baseline), "extensions": results}


def recount_unassisted_train(root, expanded=False, *, lean_subgoal=False):
    original = root / "train-unassisted-reward-check-20261203-a"
    run = root / "train-unassisted-reward-check-expanded-20261203-a" if expanded else original
    if lean_subgoal:
        run = root / "train-unassisted-reward-check-lean-subgoal-20261203-a"
    frozen = run / "cases.json"
    panel = load(frozen)
    cases = {row["id"]: row for row in panel["cases"]}
    if len(cases) != 6 or len({r["group"] for r in cases.values()}) != 6 or any(r["prefix"] for r in cases.values()):
        raise ValueError("The six distinct TRAIN groups or their empty proof prefixes changed")
    if expanded or lean_subgoal:
        if digest(frozen) != digest(original / "cases.json"):
            raise ValueError("The expanded fit must use the exact existing unassisted panel")
        excluded = {row["group"] for row in cases.values()}
        qwen_fit = "sft-lean-subgoal-20261203-b/qwen" if lean_subgoal else "sft-expanded-20261203-a"
        ouro_fit = "sft-lean-subgoal-20261203-b/ouro" if lean_subgoal else "ouro-sft-expanded-20261203-a"
        qwen = rows(root / qwen_fit / "sft-train.jsonl")
        ouro = rows(root / ouro_fit / "sft-train.jsonl")
        key = lambda row: (row["group"], row["id"], row["proof_id"])
        if len(qwen) != 576 or list(map(key, qwen)) != list(map(key, ouro)) or excluded & {row["group"] for row in qwen}:
            raise ValueError("The expanded supervised groups differ across model families or overlap the reward screen")
    expected = {(item, seed) for item in cases for seed in panel["protocol"]["seeds"]}
    observed = {}
    prompts = {}
    for model in ("qwen", "ouro"):
        out = run / model
        source = out / "episodes.jsonl"
        run_config = load(out / "run-config.json")
        if digest(frozen) != run_config["cases_sha256"]:
            raise ValueError("The policies did not use the shared frozen TRAIN panel")
        table = indexed(rows(source), lambda row: (row["id"], row["seed"]), expected)
        statuses, tokens, stop = Counter(), [], Counter()
        first_errors, early_errors, cap_diagnostics = Counter(), Counter(), Counter()
        thought_tokens = []
        elapsed = 0.0
        outcome_by_case = {item: set() for item in cases}
        for pair, row in table.items():
            if (row["statement"], row["group"]) != (cases[pair[0]]["statement"], cases[pair[0]]["group"]):
                raise ValueError("An observed item differs from the frozen proof problem")
            if prompts.setdefault(pair, row["prompt"]) != row["prompt"]:
                raise ValueError("The whole-proof arms received different instructions")
            status = row["verdict"]["status"]
            statuses[status] += 1
            first_error = row["verdict"].get("first_error") or ""
            line = row["verdict"].get("first_error_body_line")
            if status != "accepted":
                family = next((prefix for prefix in ("unknown identifier", "unknown tactic", "unknown constant", "unknown namespace",
                              "type mismatch", "application type mismatch", "invalid field", "unexpected token", "expected ",
                              "unsolved goals", "tactic ", "PILOT_EXTRA_COMMAND", "declaration uses 'sorry'")
                               if first_error.startswith(prefix)), "other" if first_error else status)
                first_errors[family] += 1
                early_errors["first_three_proof_lines" if line is not None and line <= 3 else "later_or_unlocated"] += 1
                if row["proof_cap_hit"]:
                    cap_diagnostics["first_three_lines" if line is not None and line <= 3 else "later_or_unlocated"] += 1
                    if line is not None and line <= 3 and family in (
                        "unknown identifier", "unknown tactic", "unknown constant", "unknown namespace",
                        "type mismatch", "application type mismatch", "invalid field",
                    ):
                        cap_diagnostics["early_name_or_type_error"] += 1
            outcome_by_case[pair[0]].add(status)
            tokens.append(len(row["generation"]["suffix_token_ids"]))
            thought_tokens.append(row["thought_sampled"])
            stop["thought_cap"] += bool(row["forced_closure_positions"])
            stop["proof_cap"] += row["proof_cap_hit"]
            elapsed += row["generation_seconds"]
        exact = digest(source)
        summary = load(out / "summary.json")
        if summary["episodes_sha256"] != exact or summary["verdicts"] != statuses:
            raise ValueError("The persisted summary disagrees with the raw TRAIN outcomes")
        mixed = sum("accepted" in values and len(values) > 1 and not {"setup_error", "crash"} & values
                    for values in outcome_by_case.values())
        if mixed != summary["mixed_groups"] or abs(elapsed - summary["seconds"]) > .001:
            raise ValueError("The TRAIN mixed reward count or elapsed time changed during recount")
        observed[model] = {"verdicts": statuses, "attempts": len(table), "mixed_groups": mixed,
                           "caps": stop, "median_proof_tokens": median(tokens), "first_error_families": first_errors,
                           "median_sampled_thought_tokens": median(thought_tokens), "proof_cap_diagnostics": cap_diagnostics,
                           "first_error_location": early_errors, "seconds": elapsed, "episodes_sha256": exact}
    return {"shared_cases_sha256": digest(frozen), "groups": len(cases), "arms": observed}


def compare_sft_coverage(root, *, lean_subgoal=False):
    compact = root / "train-unassisted-reward-check-20261203-a"
    larger = root / "train-unassisted-reward-check-expanded-20261203-a"
    fit_paths = (("qwen", "sft-20261203-a", "sft-expanded-20261203-a"),
                 ("ouro", "ouro-sft-20261203-a", "ouro-sft-expanded-20261203-a"))
    baseline = recount_unassisted_train(root, expanded=lean_subgoal)
    expanded = recount_unassisted_train(root, expanded=not lean_subgoal, lean_subgoal=lean_subgoal)
    if lean_subgoal:
        compact, larger = larger, root / "train-unassisted-reward-check-lean-subgoal-20261203-a"
        fit_paths = (("qwen", "sft-expanded-20261203-a", "sft-lean-subgoal-20261203-b/qwen"),
                     ("ouro", "ouro-sft-expanded-20261203-a", "sft-lean-subgoal-20261203-b/ouro"))
    if baseline["shared_cases_sha256"] != expanded["shared_cases_sha256"]:
        raise ValueError("The two SFT sizes used different reward panels")
    panel = load(compact / "cases.json")
    cells = {row["id"]: (row["concept"], row["band"]) for row in panel["cases"]}
    expected = {(case_id, seed) for case_id in cells for seed in panel["protocol"]["seeds"]}
    _, before_source, after_source = fit_paths[0]
    original_train = {r["group"]: (r["id"], r["proof_id"]) for r in rows(root / before_source / "sft-train.jsonl")}
    expanded_train = {r["group"]: (r["id"], r["proof_id"]) for r in rows(root / after_source / "sft-train.jsonl")}
    retained = sum(expanded_train.get(group) == problem for group, problem in original_train.items())
    if lean_subgoal and retained != 576:
        raise ValueError("The Lean-subgoal fit changed which proofs were trained")

    result = {}
    for model, before_name, after_name in fit_paths:
        original = compact / model
        larger_input = larger / model
        old_config = load(original / "run-config.json")
        new_config = load(larger_input / "run-config.json")
        if old_config["limits"] != new_config["limits"]:
            raise ValueError("The expanded fit used different inference limits")
        for key in ("actor_revision", "depth", "dtype"):
            if old_config["actor"].get(key) != new_config["actor"].get(key):
                raise ValueError(f"The expanded fit changed the policy base {key}")
        old_fit, new_fit = (load(root / path / "sft-summary.json") for path in (before_name, after_name))
        if old_fit["rows"] != (576 if lean_subgoal else 192) or new_fit["rows"] != 576 or old_fit["revision"] != new_fit["revision"]:
            raise ValueError("The training receipts disagree with the registered base and SFT sizes")
        if lean_subgoal:
            before_fit_protocol = load(root / before_name / "run-config.json")["protocol"]
            after_fit_protocol = load(root / after_name / "run-config.json")["protocol"]
            if before_fit_protocol != after_fit_protocol or any(old_fit[key] != new_fit[key] for key in (
                "optimizer_steps", "targets", "trainable_parameters",
            )):
                raise ValueError("The paired fit changed its training schedule or trainable projections")
            for fit_config, fit_name in ((old_config, before_name), (new_config, after_name)):
                weights = root / fit_name / "adapter/adapter_model.safetensors"
                if fit_config["actor"]["adapter_sha256"] != digest(weights):
                    raise ValueError("The evaluated adapter differs from its saved fit")
        old_rows = indexed(rows(original / "episodes.jsonl"), lambda r: (r["id"], r["seed"]), expected)
        new_rows = indexed(rows(larger_input / "episodes.jsonl"), lambda r: (r["id"], r["seed"]), expected)
        transitions = Counter()
        by_cell = defaultdict(Counter)
        phase_entry = Counter()
        matching_tokens = 0
        for pair, before in old_rows.items():
            after = new_rows[pair]
            for field in ("statement", "group", "prompt", "seed"):
                if before[field] != after[field]:
                    raise ValueError(f"The matched SFT episode changed {field}")
            old_prefix = before["generation"]["prefix_token_ids"]
            new_prefix = after["generation"]["prefix_token_ids"]
            if old_prefix and new_prefix and old_prefix != new_prefix:
                raise ValueError("The expanded fit changed the forced Lean prefix")
            phase_entry[f"{bool(old_prefix)} -> {bool(new_prefix)}"] += 1
            transition = before["verdict"]["status"] + " -> " + after["verdict"]["status"]
            transitions[transition] += 1
            concept, band = cells[pair[0]]
            by_cell[f"{concept}/{band}"][transition] += 1
            matching_tokens += before["sequence"] == after["sequence"]
        fit_keys = ("rows", "optimizer_steps", "tokens", "target_tokens", "seconds", "sft_input_sha256")
        result[model] = {"paired_verdicts": transitions, "same_sampled_sequence": matching_tokens, "paired_verdicts_by_cell": by_cell,
                         "paired_proof_phase_entry": phase_entry,
                         "before": baseline["arms"][model], "after": expanded["arms"][model],
                         "fit_before": {key: old_fit[key] for key in fit_keys}, "fit_after": {key: new_fit[key] for key in fit_keys}}
    return {"shared_cases_sha256": baseline["shared_cases_sha256"], "independent_theorem_groups": len(cells),
            "retained_original_theorem_proofs": retained, "results": result}


def recount_teacher_completion(root):
    archive = root / "train-teacher-branch-progress-20261203-a"
    run = root / "train-teacher-branch-completion-20261203-a"
    config = load(run / "run-config.json")
    previous = load(archive / "run-config.json")
    for name, expected in config["source_hashes"].items():
        if digest(archive / name) != expected:
            raise ValueError("The archived student comparison changed")
    if config["revision"] != previous["teachers"][config["protocol"]["model"]]:
        raise ValueError("The alternate prover differs from the frozen teacher revision")
    items = previous["eligible"]
    branches = ("decision_1", "decision_2")
    prefixes = {}
    for directory, inputs in config["input_hashes"].items():
        for name, expected in inputs.items():
            if digest(root / directory / name) != expected:
                raise ValueError("An original student branch source changed")
        for row in rows(root / directory / "measurements.jsonl"):
            if row["id"] in items and row["arm"] in branches:
                prefix = "</think>" + row["decision"]["text"]
                if prefixes.setdefault((row["id"], row["arm"]), prefix) != prefix:
                    raise ValueError("An archived student branch has inconsistent prefixes")

    def original_rows(path, seeds):
        expected = {(item, arm, seed) for item in items for arm in branches for seed in seeds}
        return indexed(rows(path), lambda r: (r["id"], r["arm"], r["generation"]["seed"]), expected)

    teacher_seeds = config["protocol"]["seeds"]
    student_seeds = previous["protocol"]["continuation_seeds"]
    teacher_path = run / "continuations.jsonl"
    teacher = original_rows(teacher_path, teacher_seeds)
    student = original_rows(archive / "fresh-continuations.jsonl", student_seeds)
    archived = indexed(rows(archive / "group-results.jsonl"), lambda row: row["id"], set(items))

    def count_branches(table):
        passes = Counter()
        outcomes = Counter()
        failures = set()
        for (item, arm, _), row in table.items():
            if row["group"] != archived[item]["group"] or not row["generation"]["text"].startswith(prefixes[item, arm]):
                raise ValueError("A completed candidate changed the original group or frozen prefix")
            status = row["verdict"]["status"]
            outcomes[status] += 1
            passes[item, arm] += status == "accepted"
            if status in {"setup_error", "crash"}:
                failures.add(item)
        return passes, outcomes, failures

    teacher_passes, teacher_outcomes, failures = count_branches(teacher)
    student_passes, student_outcomes, student_failures = count_branches(student)
    valid = [item for item in items if item not in failures | student_failures and not archived[item]["infrastructure_failure"]]
    informative = [item for item in valid if student_passes[item, branches[0]] != student_passes[item, branches[1]]]
    for item in items:
        if archived[item]["raw_counts"] != {arm: student_passes[item, arm] for arm in branches}:
            raise ValueError("Archived student branch pass counts disagree with their raw outcomes")
        contexts = {tuple(teacher[item, arm, seed]["context_token_ids"]) for arm in branches for seed in teacher_seeds}
        if len(contexts) != 1:
            raise ValueError("The alternate prover changed the shared reasoning context")
    teacher_choices = {}
    for item in valid:
        left, right = (teacher_passes[item, arm] for arm in branches)
        teacher_choices[item] = branches[0] if left > right else branches[1] if right > left else None
    comparisons = {}
    for rule in [*archived[items[0]]["selected"], "teacher_completion"]:
        selected = (teacher_choices if rule == "teacher_completion"
                    else {item: archived[item]["selected"][rule] for item in valid})
        scores = [(student_passes[item, choice] if choice else sum(student_passes[item, arm] for arm in branches) / 2)
                  for item, choice in selected.items()]
        decisive = [(item, selected[item]) for item in informative if selected[item]]
        utility = sum(scores) / (len(valid) * len(student_seeds)) if valid else None
        comparisons[rule] = {"mean_completion": utility, "choices_on_informative": len(decisive),
             "correct_on_informative": sum(student_passes[item, arm] == max(student_passes[item, a] for a in branches)
                                           for item, arm in decisive)}
    return {"groups": len(valid), "teacher_outcomes": teacher_outcomes, "student_outcomes": student_outcomes,
            "student_informative_groups": len(informative), "teacher_separates": sum(bool(value) for value in teacher_choices.values()),
            "teacher_separates_student_ties": sum(bool(choice) for item, choice in teacher_choices.items() if item not in informative),
            "teacher_rows_sha256": digest(teacher_path), "policies": comparisons}


def recount_teacher_policy(root):
    import math

    import verify

    run = root / "train-qwen-rl-teacher_progress-20261203-a"
    config = load(run / "run-config.json")
    recipe = config["teacher_progress"]
    options = config["config"]
    if config["terminal_weighting"] != "attempt_mean" or digest(root / recipe["calibration"]) != recipe["calibration_sha256"]:
        raise ValueError("The teacher update is detached from its balanced objective or calibration")
    rollout_path = run / "value-rollouts.jsonl"
    values = {}
    statuses = Counter()
    seeds = set(recipe["lookahead_seeds"])
    for row in rows(rollout_path):
        generation = row["generation"]
        if generation["seed"] not in seeds or not generation["text"].startswith("</think>" + row["student_prefix"]):
            raise ValueError("The Kimina value rollout changed a seed or committed Lean prefix")
        key = (row["id"], tuple(row["student_context_ids"]), tuple(row["student_prefix_ids"]))
        status = row["verdict"]["status"]
        if generation["seed"] in values.setdefault(key, {}):
            raise ValueError("Duplicate teacher evidence for the same seed and state")
        values[key][generation["seed"]] = status
        statuses[status] += 1
    runtime_failures = {"setup_error", "crash"}
    if any(set(points) != seeds for points in values.values()):
        raise ValueError("Incomplete before or after estimates")

    def empirical(points):
        return (None if runtime_failures.intersection(points.values())
                else sum(status == "accepted" for status in points.values()) / len(seeds))

    episode_path = run / "episodes.jsonl"
    episodes = rows(episode_path)
    updates = indexed(rows(run / "updates.jsonl"), lambda row: row["id"], set(config["train_ids"]))
    shortcuts = 0
    nonzero = Counter()
    measurements = {}
    used = set()
    verify.HEADER += "set_option autoImplicit false\n"
    with verify.Verifier(root / "cache/lean-runtime", run / "independent-lean") as verifier:
        for item, record in updates.items():
            samples = [r for r in episodes if r["id"] == item]
            if len(samples) != options["samples_per_group"] or len({r["seed"] for r in samples}) != len(samples):
                raise ValueError("Missing or duplicated student policy episodes")
            terminal = [float(r["verdict"]["status"] == "accepted") for r in samples]
            if sum(terminal) != record["accepted"]:
                raise ValueError("Whole-proof outcomes disagree with the update receipt")
            process_scores = {}
            for i, sample in enumerate(samples):
                process = sample["process"]
                if "before_value" not in process:
                    continue
                context = (item, tuple(sample["context_ids"]))
                before_key = (*context, tuple(sample["generation"]["prefix_token_ids"]))
                after_key = (*context, tuple(process["choice"]["prefix_ids"]))
                before = empirical(values[before_key])
                used.add(before_key)
                if after_key in values:
                    after = empirical(values[after_key])
                    used.add(after_key)
                else:
                    prefix = process["choice"]["text"]
                    if not prefix.startswith("\n\n```lean\n"):
                        raise ValueError("A purported complete proof changed the Lean fence")
                    body = prefix.removeprefix("\n\n```lean\n").partition("```")[0]
                    if verifier.check(sample["statement"], body)["status"] != "accepted":
                        raise ValueError("The alternate-prover terminal shortcut failed an independent Lean replay")
                    after = 1.0
                    shortcuts += 1
                if (before, after) != (process["before_value"], process["after_value"]):
                    raise ValueError("The policy update uses values inconsistent with raw Lean outcomes")
                if before is None or after is None:
                    if process["tokens"]:
                        raise ValueError("A failed estimate affected sampled tokens")
                    continue
                clip = options["value_clip"]
                score = max(-clip, min(clip, after - before))
                offset = sample["thought_sampled"]
                positions = sample["sampled_positions"][offset:offset + process["tokens"]]
                measured_tokens = [sample["sequence"][index] for index in positions]
                if score != process["score"] or measured_tokens != process["choice"]["action_token_ids"]:
                    raise ValueError("The process score or credited student-token mask changed")
                process_scores[i] = score
            measurements[item] = {"scored_student_branches": len(process_scores), "distinct_clipped_scores": len(set(process_scores.values())),
                                  "accepted": record["accepted"], "state": record["state"]}
            for i, applied in enumerate(record["samples"]):
                terminal_advantage = terminal[i] - (sum(terminal) - terminal[i]) / (len(terminal) - 1)
                local = process_scores.get(i)
                process_advantage = (local - (sum(process_scores.values()) - local) / (len(process_scores) - 1)
                                     if local is not None and len(process_scores) > 1 else 0.0)
                if not math.isclose(applied["terminal_advantage"], terminal_advantage, abs_tol=1e-12) or not math.isclose(
                        applied["process_advantage"], process_advantage, abs_tol=1e-12):
                    raise ValueError("Applied student credit disagrees with the independently reconstructed advantage")
                nonzero["terminal"] += terminal_advantage != 0
                nonzero["process"] += process_advantage != 0
    if used != set(values):
        raise ValueError("The policy trace omits a teacher value rollout")
    summary = load(run / "summary.json")
    if digest(run / "adapter/adapter_model.safetensors") != summary["adapter_sha256"]:
        raise ValueError("The policy update receipt points to another adapter")
    return {"episodes": len(episodes), "teacher_generations": statuses, "teacher_states": len(values),
            "replayed_terminal_shortcuts": shortcuts, "nonzero_sample_advantages": nonzero,
            "by_group": measurements, "episodes_sha256": digest(episode_path), "teacher_rollouts_sha256": digest(rollout_path)}


def recount_checked_hint_context(root):
    run = root / "dev-20261203-checked-hint-context-a"
    receipt = load(run / "run-config.json")
    config = receipt["protocol"]
    cases = {item["id"]: item for item in config["cases"]}
    arms = ("scratch_neutral", "scratch_checked", "failed_neutral", "failed_checked")
    expected = {(item, arm, seed) for item in cases for arm in arms for seed in config["seeds"]}
    source_rows = {}
    for path, wanted in receipt["sources_sha256"].items():
        if digest(root / path) != wanted:
            raise ValueError("The archived failed context changed")
        source_rows.update({r["id"]: r for r in rows(root / path) if r["id"] in cases and cases[r["id"]]["source"] == path})
    checks = indexed(rows(run / "checks.jsonl"), lambda row: row["id"], set(cases))
    for item, proof in checks.items():
        if (proof["failure"]["first_error"] != source_rows[item]["verdict"]["first_error"]
                or proof["reference"]["status"] != "accepted" or proof["hint_check"]["status"] != "accepted"):
            raise ValueError("A checked hint or archived failure failed the recorded source audit")
    outcomes = run / "outcomes.jsonl"
    table = indexed(rows(outcomes), lambda r: (r["id"], r["arm"], r["generation"]["seed"]), expected)
    by_case = {}
    for item, case in cases.items():
        original = source_rows[item]
        diagnostic = original["verdict"]["first_error"]
        excerpt = "\nEarlier failed Lean proof excerpt:\n" + json.dumps(original["body"][:config["excerpt_characters"]], ensure_ascii=False)
        diagnostic_block = "\nLean diagnostic from that earlier attempt:\n" + json.dumps(diagnostic, ensure_ascii=False)
        counts = {}
        neutral_notes = set()
        normalized_prompts = set()
        for arm in arms:
            verdicts = Counter()
            repeated = 0
            for seed in config["seeds"]:
                row = table[item, arm, seed]
                generation = row["generation"]
                prompt = generation["prompt"]
                note = "\nProof planning note:\n" + row["hint"]
                if arm.endswith("_checked"):
                    if row["hint"] != case["hint"]:
                        raise ValueError("A sampled checked hint changed from the registered text")
                else:
                    if row["hint"] not in config["neutral_hints"]:
                        raise ValueError("A sampled neutral hint was outside the registered controls")
                    neutral_notes.add(row["hint"])
                shows_failure = arm.startswith("failed_")
                if (diagnostic_block not in prompt or note not in prompt or (excerpt in prompt) != shows_failure):
                    raise ValueError("A matched retry prompt changed its intended intervention")
                normalized_prompts.add(prompt.replace(note, "", 1).replace(excerpt, "", 1))
                verdicts[row["verdict"]["status"]] += 1
                repeated += row["verdict"].get("first_error") == diagnostic
            counts[arm] = {"verdicts": verdicts, "repeated_exact_diagnostic": repeated}
        if len(neutral_notes) != 1 or len(normalized_prompts) != 1:
            raise ValueError("The retry prompts differ beyond the two planned factors")
        by_case[item] = counts
    return {"attempts": len(table), "theorem_groups": len(cases), "by_case": by_case, "episodes_sha256": digest(outcomes)}


def recount_unassisted_teacher_credit(root):
    import math

    source = root / "train-unassisted-reward-check-expanded-20261203-a"
    measured = root / "train-unassisted-teacher-credit-20261203-a"
    binding = load(measured / "run-config.json")
    seeds = set(binding["protocol"]["lookahead_seeds"])
    clip = binding["value_clip"]
    limits = {"setup_error", "crash"}
    result = {}
    for model in ("qwen", "ouro"):
        output = measured / model
        original = source / model / "episodes.jsonl"
        if digest(original) != binding["data"][model]["after"]["episodes_sha256"]:
            raise ValueError("The unassisted reward source changed after recording")
        episode_rows = rows(original)
        expected = {(r["id"], r["seed"]) for r in episode_rows}
        branches = indexed(rows(output / "branches.jsonl"), lambda r: (r["id"], r["seed"]), expected)
        lookup = defaultdict(dict)
        verdicts = Counter()
        for row in rows(output / "value-rollouts.jsonl"):
            key = (row["id"], tuple(row["student_context_ids"]), tuple(row["student_prefix_ids"]))
            generation = row["generation"]
            seed = generation["seed"]
            if seed not in seeds or seed in lookup[key] or not generation["text"].startswith("</think>" + row["student_prefix"]):
                raise ValueError("A teacher completion repeated a seed or changed the student prefix")
            status = row["verdict"]["status"]
            lookup[key][seed] = status
            verdicts[status] += 1
        if any(set(statuses) != seeds for statuses in lookup.values()):
            raise ValueError("The teacher state lacks a matched seed")

        def value(key):
            if key not in lookup:
                raise ValueError("A recorded decision lacks its before-state teacher rollouts")
            statuses = list(lookup[key].values())
            return None if limits.intersection(statuses) else statuses.count("accepted") / len(seeds)

        pairs = defaultdict(set)
        open_pairs = defaultdict(set)
        totals = Counter()
        consumed = set()
        for episode in episode_rows:
            item, seed = episode["id"], episode["seed"]
            row = branches[item, seed]
            decision = row["process"]
            if "choice" not in decision:
                continue
            totals["recovered_decisions"] += 1
            identity = (item, tuple(episode["context_ids"]))
            before = (*identity, tuple(episode["generation"]["prefix_token_ids"]))
            after = (*identity, tuple(decision["choice"]["prefix_ids"]))
            consumed.add(before)
            if after in lookup:
                consumed.add(after)
                reproduced_after = value(after)
            else:
                # The collection's source verifier checked a terminal prefix.
                reproduced_after = 1.0
                totals["accepted_prefix_shortcuts"] += 1
            reproduced_before = value(before)
            if (reproduced_before, reproduced_after) != (decision["before_value"], decision["after_value"]):
                raise ValueError("A before/after value differs from its raw verifier results")
            if not decision["tokens"]:
                continue
            start = episode["thought_sampled"]
            positions = episode["sampled_positions"][start:start + decision["tokens"]]
            if [episode["sequence"][i] for i in positions] != decision["choice"]["action_token_ids"]:
                raise ValueError("The projected process reward is detached from the student sample")
            reward = max(-clip, min(clip, reproduced_after - reproduced_before))
            if not math.isclose(reward, decision["score"], abs_tol=1e-12):
                raise ValueError("The recorded block reward does not match the clipped value difference")
            pairs[item].add(reward)
            if row["lean_local"] == "state":
                open_pairs[item].add(reward)
            totals["valued_decisions"] += 1
        if consumed != set(lookup):
            raise ValueError("Unused teacher verifier outcomes appeared in the measurement")
        summaries = load(output / "summary.json")
        distinct = sum(len(scores) > 1 for scores in pairs.values())
        distinct_open = sum(len(scores) > 1 for scores in open_pairs.values())
        if distinct != summaries["contrasting_groups"] or distinct_open != summaries["contrasting_open_groups"]:
            raise ValueError("Recount differs from the recorded process contrasts")
        for item in {item for item, _ in expected}:
            parts = [r for (theorem, _), r in branches.items() if theorem == item and r["process"]["tokens"]]
            total = sum(r["process"]["score"] for r in parts)
            for branch in parts:
                score = branch["process"]["score"]
                expected_advantage = score - (total - score) / (len(parts) - 1) if len(parts) > 1 else 0.0
                if not math.isclose(branch["advantage"], expected_advantage, abs_tol=1e-12):
                    raise ValueError("The logged process advantages differ from matched decision outcomes")
        result[model] = {**totals, "attempts": len(episode_rows), "contrast": distinct, "open_state_contrast": distinct_open,
                         "teacher_verdicts": verdicts}
    return result


def recount_teacher_credit_crossover(root, *, fixed_block=False):
    source = root / ("train-unassisted-fixed-block-plans-20261203-a" if fixed_block
                     else "train-unassisted-credit-crossover-20261203-a")
    receipt = load(source / "run-config.json")
    config = receipt["protocol"]
    result = {}
    arms = ("empty", "shared_block") if fixed_block else ("empty", "lower_archived_reward", "higher_archived_reward")
    for model, reported in load(source / "summary.json").items():
        if "status" in reported:
            result[model] = reported
            continue
        evidence = source / model / "rollouts.jsonl"
        if digest(evidence) != reported["rollouts_sha256"]:
            raise ValueError("The plan-by-block rollout log changed")
        plans = {tuple(row["student_plan_seeds"]): row for row in reported["contexts"]}
        expected = {(plan, arm, seed) for plan in plans for arm in arms for seed in config["seeds"]}
        table = indexed(rows(evidence), lambda r: (tuple(r["plan_seeds"]), r["arm"], r["seed"]), expected)
        prefix = {}
        context = {}
        counts = defaultdict(Counter)
        for (plan, arm, seed), row in table.items():
            generation = row["generation"]
            if (row["given_proof_tokens"] + row["suffix_budget"] != config["total_proof_tokens_after_fence"]
                    or generation["budget"] != row["suffix_budget"] or generation["seed"] != seed
                    or len(generation["suffix_token_ids"]) > row["suffix_budget"]):
                raise ValueError("The crossed conditions do not share their registered total budget")
            if (context.setdefault(plan, row["context_token_ids"]) != row["context_token_ids"]
                    or prefix.setdefault(arm, row["student_prefix"]) != row["student_prefix"]
                    or not generation["text"].startswith("</think>" + row["student_prefix"])):
                raise ValueError("The crossed replay altered its assigned plan or Lean block")
            counts[plan, arm][row["verdict"]["status"]] += 1
        comparisons = []
        for plan, documented in plans.items():
            for arm in arms:
                if dict(counts[plan, arm]) != documented["arms"][arm]["verdicts"]:
                    raise ValueError("The paired summary differs from the raw Lean verdicts")
            accepted = {arm: counts[plan, arm]["accepted"] for arm in arms}
            difference = {"block_minus_empty": accepted["shared_block"] - accepted["empty"]} if fixed_block else {
                "high_minus_low": accepted["higher_archived_reward"] - accepted["lower_archived_reward"]}
            comparisons.append({"plan_seeds": plan, "accepted": accepted, **difference})
        result[model] = {"id": reported["id"], "pairs": len(table), "comparisons": comparisons,
                         "rollouts_sha256": reported["rollouts_sha256"]}
        if fixed_block:
            archived = reported["archived_reward_by_plan"]
            if sorted(row["seed"] for row in archived) != sorted(seed for plan in plans for seed in plan):
                raise ValueError("The crossed contexts differ from the archived student plan identities")
            result[model]["archived_reward_by_plan"] = archived
    return result


def recount_expanded_headroom(root, *, wider_ouro=False, models=("qwen", "ouro")):
    source = root / "train-unassisted-reward-check-expanded-20261203-a"
    run = root / "train-expanded-headroom-20261203-a"
    audit_path = root / "run-2413.expanded-cap-recount.jsonl"
    audit, = rows(audit_path)
    audit = audit["expanded_train_reward"]
    result = {}

    def key(row):
        return row["id"], row["seed"]

    for model in models:
        baseline = source / model
        replay = root / "train-expanded-headroom-20261203-b/ouro" if wider_ouro and model == "ouro" else run / model
        replay_config = load(replay / "run-config.json")
        baseline_config = load(baseline / "run-config.json")
        baseline_rows = baseline / "episodes.jsonl"
        if wider_ouro and model == "ouro" and (not replay_config.get("wider_ouro_recovery")
                or (replay_config.get("visible_gpu_bytes") or 0) < 32 * 1024**3):
            raise ValueError("The Ouro recovery does not bind to the larger memory allocation")
        if (replay_config["archived_receipt"] != baseline_config or replay_config["actor"] != baseline_config["actor"]
                or replay_config["archive_audit_sha256"] != digest(audit_path)
                or digest(baseline_rows) != audit["arms"][model]["episodes_sha256"]
                or baseline_config["cases_sha256"] != audit["shared_cases_sha256"]):
            raise ValueError("The headroom run is not bound to the frozen baseline")
        original = rows(baseline_rows)
        original_by_key = {key(row): row for row in original}
        if len(original_by_key) != len(original) or len(original) != audit["arms"][model]["attempts"]:
            raise ValueError("The baseline has missing or duplicate episodes")
        selection = load(replay / "selection.json")
        first_thought_cap = next((key(r) for r in original if r["forced_closure_positions"]), None)
        proof_caps = [key(r) for r in original if r["proof_cap_hit"]]
        screen = selection["proof_screen"]
        if [key(r) for r in screen] != proof_caps[:len(screen)]:
            raise ValueError("The proof screen changed the registered candidate order")
        open_candidates = [key(r) for r in screen if r["status"] == "open_prefix"]
        first_open = open_candidates[0] if open_candidates else None
        if (open_candidates and (len(open_candidates) != 1 or first_open != key(screen[-1]))) or (
            not open_candidates and len(screen) != len(proof_caps)
        ):
            raise ValueError("The proof screen did not stop at the first eligible candidate")
        for row in screen:
            forced = bool(original_by_key[key(row)]["forced_closure_positions"])
            if forced != (row["status"] == "forced_thinking_boundary") or row["status"] not in {
                "forced_thinking_boundary", "open_prefix", "no_open_prefix",
            }:
                raise ValueError("The proof screen eligibility flags disagree with the original boundary")
        expected = {"longer_thinking": first_thought_cap, "longer_proof": first_open}
        if expected != {phase: key(row) if row else None for phase, row in selection["eligible"].items()}:
            raise ValueError("A replay used a different original episode than prescribed")

        extension_path = replay / "episodes.jsonl"
        extensions = indexed(rows(extension_path) if extension_path.exists() else [], lambda r: r["phase"],
                             {phase for phase, episode in expected.items() if episode is not None})
        protocol = replay_config["protocol"]
        baseline_cap = protocol["baseline_tokens_per_phase"]
        extended_cap = protocol["extended_tokens_in_capped_phase"]
        if (baseline_config["limits"]["reasoning_tokens"] != baseline_cap
                or baseline_config["limits"]["suffix_tokens"] != baseline_cap or extended_cap <= baseline_cap):
            raise ValueError("The registered phase limits changed")
        counts = {}
        summary = load(replay / "summary.json")
        for phase, pair in expected.items():
            if pair is None:
                if summary[phase] != {"state": "no_eligible_attempt"}:
                    raise ValueError("Missing eligibility reported as an outcome")
                counts[phase] = summary[phase]
                continue
            before, after = original_by_key[pair], extensions[phase]
            if any(before[field] != after[field] for field in ("id", "seed", "group", "statement", "prompt")):
                raise ValueError("A phase replay changed its case, prompt or RNG seed")
            if after["generation"]["seed"] != before["generation"]["seed"]:
                raise ValueError("A phase replay changed its proof RNG seed")
            proof_lengths = [len(row["generation"]["suffix_token_ids"]) for row in (before, after)]
            thought_lengths = [row["thought_sampled"] for row in (before, after)]
            forced = [len(row["forced_closure_positions"]) for row in (before, after)]
            native_positions = before["sampled_positions"]
            if phase == "longer_thinking":
                boundary, = before["forced_closure_positions"]
                if thought_lengths[0] + forced[0] != baseline_cap or thought_lengths[1] + forced[1] > extended_cap or proof_lengths[1] > baseline_cap:
                    raise ValueError("A thinking extension violated its registered limits")
                matched = sum(i < boundary for i in native_positions)
            else:
                boundary = len(before["sequence"])
                if (proof_lengths[0] != baseline_cap or proof_lengths[1] > extended_cap or thought_lengths[1] + forced[1] > baseline_cap
                        or before["context_ids"] != after["context_ids"]):
                    raise ValueError("A proof extension violated its registered limits")
                matched = len(native_positions)
            if before["sequence"][:boundary] != after["sequence"][:boundary]:
                raise ValueError("A phase replay changed the sampled prefix before the original cap")
            comparable = {"id": pair[0], "seed": pair[1], "recorded_baseline": before["verdict"]["status"],
                          "extended": after["verdict"]["status"], "thought_tokens": thought_lengths,
                          "same_first_error": before["verdict"].get("first_error") == after["verdict"].get("first_error"),
                          "proof_tokens": proof_lengths, "seconds": [row["generation_seconds"] for row in (before, after)]}
            if comparable != summary[phase]:
                raise ValueError("The summary disagrees with the paired source rows")
            counts[phase] = {**comparable, "matched_sampled_tokens": matched, "forced_thought_closure": forced,
                             "first_error_body_line": [row["verdict"].get("first_error_body_line") for row in (before, after)]}
        result[model] = {"attempts": counts, "proof_candidates_checked": len(screen), "proof_cap_total": len(proof_caps),
                         "replay_rows_sha256": digest(extension_path) if extension_path.exists() else None}
    return result


def recount_expanded_sft_plan_targets(root):
    from transformers import AutoTokenizer

    from grader_pilot import ACTOR
    from ouro_dev import checkpoint

    qwen = root / "sft-expanded-20261203-a"
    ouro = root / "ouro-sft-expanded-20261203-a"
    qwen_revision = load(qwen / "sft-summary.json")["revision"]
    ouro_snapshot, ouro_release = checkpoint(root)
    if ouro_release["revision"] != load(ouro / "sft-summary.json")["revision"]:
        raise ValueError("Ouro's tokenizer and trained adapter revisions differ")
    tokenizers = {
        "qwen": AutoTokenizer.from_pretrained(ACTOR, revision=qwen_revision, local_files_only=True),
        "ouro": AutoTokenizer.from_pretrained(ouro_snapshot, local_files_only=True),
    }
    result = {}
    paired_text = {}
    for model, source in (("qwen", qwen), ("ouro", ouro)):
        path = source / "sft-train.jsonl"
        receipt = load(source / "sft-input-receipt.json")
        fit = load(source / "sft-summary.json")
        if digest(path) != receipt["sha256"] or digest(path) != fit["sft_input_sha256"]:
            raise ValueError("The inspected targets differ from the fitted cohort")
        tokenizer = tokenizers[model]
        delimiter, = tokenizer.encode("</think>", add_special_tokens=False)
        buckets = defaultdict(list)
        data = rows(path)
        seen = set()
        for row in data:
            target = row["target_tokens"]
            if target.count(delimiter) != 1:
                raise ValueError("A supervised target has an ambiguous thinking boundary")
            boundary = target.index(delimiter)
            text = tokenizer.decode(target[:boundary], skip_special_tokens=False)
            if not text.startswith("Lean proof plan: "):
                raise ValueError("An inspected target differs from the archived plan template")
            key = row["id"], row["group"], row["proof_id"]
            if key in seen:
                raise ValueError("The inspected targets repeat a supervised proof")
            seen.add(key)
            if paired_text.setdefault(key, text) != text:
                raise ValueError("The two supervised outlines differ in content")
            fallback = text.strip() == "Lean proof plan: Use the hypotheses to close the stated goal."
            buckets[row["band"]].append((boundary, fallback))
        if seen != paired_text.keys() or len(data) != fit["rows"]:
            raise ValueError("The inspected targets have missing or unmatched rows")
        result[model] = {"rows_sha256": digest(path), "bands": {
            band: {"rows": len(entries), "fallback": sum(fallback for _, fallback in entries),
                   "median_planning_tokens": median(length for length, _ in entries),
                   "maximum_planning_tokens": max(length for length, _ in entries)} for band, entries in buckets.items()}}
    return result


def recount_inference_trace_probe(source, receipt, original, spec):
    report_path = source / "inference-trace-probe.json"
    evidence_path = source / "inference-trace-probe.jsonl"
    report = load(report_path)
    if digest(report_path) != receipt["inference_trace_probe_sha256"] or digest(evidence_path) != report["probe_rows_sha256"]:
        raise ValueError("The traced and untraced replay evidence changed after inference")
    panel = load(original)["cases"]
    pairs = [(row["id"], seed) for row, seed in zip((panel[0], panel[-1]), spec["seeds"], strict=True)]
    table = indexed(rows(evidence_path), lambda row: (row["id"], row["seed"], row["record_supports"]),
                    {(item, seed, traced) for item, seed in pairs for traced in (True, False)})
    comparisons = []
    totals = Counter()
    for item, seed in pairs:
        recorded, light = (table[item, seed, state] for state in (True, False))
        if recorded["support_count"] != len(recorded["sampled_positions"]) or light["support_count"] != 0:
            raise ValueError("A replay arm added or dropped sampling support rows")
        for row in (recorded, light):
            totals[str(row["record_supports"])] += row["generation_seconds"]
            if row["thought_sampled"] >= spec["thinking_tokens"] or len(row["generation"]["suffix_token_ids"]) > spec["proof_tokens"]:
                raise ValueError("A trace replay exceeded its registered budget")
        same_tokens = all(recorded[key] == light[key] for key in (
            "prompt", "sequence", "body", "context_ids", "sampled_positions", "forced_closure_positions", "generation",
        ))
        result_keys = {"status", "first_error", "first_error_body_line", "axioms"}
        same_verdict = ({key: recorded["verdict"].get(key) for key in result_keys}
                        == {key: light["verdict"].get(key) for key in result_keys})
        comparisons.append({"id": item, "seed": seed, "tokens_identical": same_tokens, "lean_agrees": same_verdict})
    saving = 1 - totals["False"] / totals["True"]
    record = any(not (row["tokens_identical"] and row["lean_agrees"]) for row in comparisons) or saving < spec["minimum_relative_time_saving"]
    if (report["checks"] != comparisons or report["elapsed_seconds"] != totals or report["relative_time_saving"] != saving
            or report["record_supports"] != record or receipt["recorded_sampling_supports"] != record):
        raise ValueError("The evaluation used a sampler that disagrees with its paired check")
    return report


def recount_curriculum_reward_screen(root):
    run = root / "train-unassisted-curriculum-20261204-d"
    controls = load(run / "solver-controls.json")
    if (any(controls[name]["outcome"] != "solver_proved" for name in ("nat_add_zero", "nat_mod_eq"))
            or controls["false_goal"]["outcome"] != "solver_unsolved"):
        raise ValueError("The logged solver controls are inconsistent with their required outcomes")
    cases_path = run / "cases.json"
    manifest = load(cases_path)
    config = manifest["protocol"]
    cases = {record["id"]: record for record in manifest["cases"]}
    if len(cases) != 6 or len({case["group"] for case in cases.values()}) != 6 or any(case["prefix"] for case in cases.values()):
        raise ValueError("The curriculum lost its six distinct unassisted cases")
    screened_path = run / "screen.jsonl"
    if digest(screened_path) != manifest["screen_sha256"]:
        raise ValueError("The solver screen changed after selecting cases")
    screened = {row["id"]: row for row in rows(screened_path)}
    concepts = defaultdict(dict)
    for case in cases.values():
        adjudicated = screened[case["id"]]
        if adjudicated["reference"] != "accepted" or adjudicated["outcome"] != case["band"]:
            raise ValueError("A selected curriculum case did not pass its Lean screen")
        concepts[case["concept"]][case["band"]] = case["reference_tokens"]
    for lengths in concepts.values():
        if set(lengths) != {"solver_proved", "solver_unsolved"} or max(lengths.values()) - min(lengths.values()) > config["maximum_reference_token_difference"]:
            raise ValueError("The symbolic comparison is missing its length-matched control")
    old_groups = set()
    for filename, expected in manifest["exclusion_artifacts"].items():
        path = root / filename
        if digest(path) != expected:
            raise ValueError("The curriculum exclusion source changed")
        old = rows(path) if path.suffix == ".jsonl" else load(path)["cases"]
        old_groups.update(row["group"] for row in old)
    if old_groups & {case["group"] for case in cases.values()}:
        raise ValueError("The curriculum reused a trained or previously studied group")
    expected = {(item, seed) for item in cases for seed in config["seeds"]}
    prompts, report, mixed_ids = {}, {}, {}
    for model in ("qwen", "ouro"):
        source = run / model
        archived = root / "train-unassisted-reward-check-expanded-20261203-a" / model
        baseline = load(archived / "run-config.json")
        receipt = load(source / "run-config.json")
        if receipt["actor"] != baseline["actor"] or receipt["limits"] != baseline["limits"] or receipt["cases_sha256"] != digest(cases_path):
            raise ValueError("The curriculum changed its archived actor, inference limits, or frozen cases")
        original = root / "train-unassisted-reward-check-20261203-a/cases.json"
        trace_probe = recount_inference_trace_probe(source, receipt, original, config["inference_trace_probe"])
        episodes = source / "episodes.jsonl"
        table = indexed(rows(episodes), lambda row: (row["id"], row["seed"]), expected)
        status = defaultdict(Counter)
        group_statuses, uncapped_statuses = defaultdict(set), defaultdict(set)
        for (item, seed), row in table.items():
            if any(row[field] != cases[item][field] for field in ("statement", "group")) or prompts.setdefault((item, seed), row["prompt"]) != row["prompt"]:
                raise ValueError("A curriculum rollout changed its matched theorem or prompt")
            label = row["verdict"]["status"]
            status[cases[item]["band"]][label] += 1
            group_statuses[item].add(label)
            if label == "accepted" or not row["proof_cap_hit"]:
                uncapped_statuses[item].add(label)
        mixed_ids[model] = {item for item, labels in group_statuses.items() if {"accepted", "rejected"} <= labels}
        uncapped = sorted(item for item, labels in uncapped_statuses.items() if {"accepted", "rejected"} <= labels)
        summary = load(source / "summary.json")
        outcomes = Counter(row["verdict"]["status"] for row in table.values())
        if digest(episodes) != summary["episodes_sha256"] or len(mixed_ids[model]) != summary["mixed_groups"] or outcomes != summary["verdicts"]:
            raise ValueError("The curriculum rollouts differ from their original report")
        report[model] = {"attempts": len(table), "by_solver_class": status, "mixed_theorems": sorted(mixed_ids[model]),
                         "mixed_with_uncapped_rejection": uncapped, "episodes_sha256": summary["episodes_sha256"],
                         "inference_trace_probe": trace_probe}
    return {"groups": len(cases), "paired_reference_tokens": concepts, "shared_mixed_theorems": sorted(mixed_ids["qwen"] & mixed_ids["ouro"]),
            "actors": report, "cases_sha256": digest(cases_path)}


def recount_activation_span(root):
    run = root / "train-activation-span-20261204-a"
    archived = root / "train-activation-20261203-a"
    receipt = load(run / "run-config.json")
    config = receipt["protocol"]
    old = load(archived / "run-config.json")
    if (receipt["source_discovery_sha256"] != digest(archived / "discovery.jsonl") or receipt["actor"] != old["actor"]
            or receipt["source_manifest_sha256"] != old["source_manifest_sha256"] or receipt["layer_index"] != old["layer_index"]):
        raise ValueError("The span replay is not bound to the original paired activation experiment")
    source = run / "patches.jsonl"
    summary = load(run / "summary.json")[config["id"]]
    if summary["state"] != "completed" or not 2 <= summary["prefix_span_tokens"] <= config["max_shared_prefix_span"]:
        raise ValueError("The registered alignment or one of the controls failed")
    arms = {"recipient": "recipient", "sham": "recipient", "donor": "donor", "good_to_bad": "recipient",
            "bad_to_good": "donor", "matched_noise": "recipient", "good_to_bad_last_token": "recipient"}
    discovered = rows(archived / "discovery.jsonl")
    frozen = {}
    for role, status in (("donor", "accepted"), ("recipient", "rejected")):
        original, = [row for row in discovered if row["id"] == config["id"] and "verdict" in row
                     and row["thought"]["seed"] == summary[f"{role}_thought_seed"] and row["verdict"]["status"] == status]
        frozen[role] = original
    expected = {(name, seed) for name in arms for seed in config["test_proof_seeds"]}
    table = indexed(rows(source), lambda row: (row["arm"], row["generation"]["seed"]), expected)
    counts = defaultdict(Counter)
    decisions, comparable, outputs = Counter(), Counter(), Counter()
    for (arm, seed), row in table.items():
        baseline = table[arms[arm], seed]
        generation = row["generation"]
        if (row["id"] != config["id"] or row["context_token_ids"] != baseline["context_token_ids"]
                or generation["budget"] != config["suffix_tokens"]
                or generation["prefix_token_ids"] != frozen["recipient"]["generation"]["prefix_token_ids"]
                or row["context_token_ids"] != frozen[arms[arm]]["context_token_ids"]):
            raise ValueError("A patched branch changed its shared Lean prefix, reasoning context, or budget")
        equal_tokens = generation["suffix_token_ids"] == baseline["generation"]["suffix_token_ids"]
        if arm == "sham" and not equal_tokens:
            raise ValueError("A clone-only sham changed the generated token IDs")
        counts[arm][row["verdict"]["status"]] += 1
        outputs[arm] += not equal_tokens
        decision, baseline_decision = row["decision"], baseline["decision"]
        if decision is not None and baseline_decision is not None:
            comparable[arm] += 1
            decisions[arm] += decision["action_token_ids"] != baseline_decision["action_token_ids"]
    if counts != summary["outcomes"]:
        raise ValueError("The saved patch summary disagrees with the paired source outcomes")
    return {"id": config["id"], "rows": len(table), "prefix_span_tokens": summary["prefix_span_tokens"],
            "verdicts": counts, "changed_outputs": outputs, "changed_comparable_decisions": decisions, "comparable_decisions": comparable,
            "source_sha256": digest(source)}


def recount_shared_state_teacher(root):
    source = root / "train-unassisted-curriculum-20261204-d"
    run = root / "train-shared-state-teacher-20261204-a"
    config = load(run / "run-config.json")["protocol"]
    teacher = load(run / "teacher-receipt.json")
    curriculum, = rows(root / f"run-{config['source_job']}.curriculum-recount.jsonl")
    curriculum = curriculum["curriculum_reward_screen"]
    result = {}
    for model in ("qwen", "ouro"):
        out = run / model
        pair_path = out / "pairs.json"
        receipt = load(out / "run-config.json")
        current = source / model
        original = load(current / "run-config.json")
        evidence = current / "episodes.jsonl"
        if (digest(pair_path) != teacher["pair_files_sha256"][model] or receipt["actor"] != original["actor"]
                or receipt["decoder"] != original["limits"] or digest(evidence) != curriculum["actors"][model]["episodes_sha256"]):
            raise ValueError("A paired replay does not bind to its frozen student evidence")
        archived = {(row["id"], row["seed"]): row for row in rows(evidence)}
        pairs = load(pair_path)
        panel = load(source / "cases.json")
        expected_items = {case["id"] for case in panel["cases"] if case["band"] == config["solver_class"]}
        if len(pairs) != len(expected_items) or {pair["case"]["id"] for pair in pairs} != expected_items:
            raise ValueError("The proposal screen changed its starting cohort")
        paired = {pair["case"]["id"]: pair for pair in pairs if pair["state"] == "paired"}
        proposals_path = out / "proposals.jsonl"
        proposals = {(row["id"], row["generation"]["seed"]): row for row in rows(proposals_path)} if proposals_path.exists() else {}
        expected = {(item, index, seed) for item in paired for index in (0, 1) for seed in config["continuation_seeds"]}
        tables = {}
        for prover in ("student", "teacher"):
            path = out / f"{prover}.jsonl"
            tables[prover] = indexed(rows(path) if path.exists() else [],
                                     lambda row: (row["id"], row["branch"], row["generation"]["seed"]), expected)
        coverage = Counter(pair["state"] for pair in pairs)
        scores, counts = Counter(), Counter()
        details = []
        for item, pair in paired.items():
            origin = archived[item, pair["plan_seed"]]
            if (origin["context_ids"] != pair["context_ids"] or origin["prompt"] != pair["prompt"]
                    or origin["generation"]["prefix_token_ids"] != pair["fence_ids"] or origin["statement"] != pair["case"]["statement"]):
                raise ValueError("A pair changed its original context, theorem prompt, or fence")
            first, second = pair["branches"]
            if first["action_token_ids"] == second["action_token_ids"]:
                raise ValueError("A comparison used identical blocks")
            for choice in pair["branches"]:
                proposal = proposals[item, choice["source_seed"]]
                action = proposal["generation"]["suffix_token_ids"][:len(choice["action_token_ids"])]
                if (proposal["context_ids"] != pair["context_ids"] or proposal["lean_state"]["status"] != "state"
                        or proposal["choice"] != choice or action != choice["action_token_ids"]
                        or pair["fence_ids"] + action != choice["prefix_ids"]):
                    raise ValueError("A compared block is not an exact executable student sample")
            probabilities = {}
            all_verdicts = {}
            for prover, table in tables.items():
                contexts = set()
                probabilities[prover] = []
                all_verdicts[prover] = []
                for index, choice in enumerate(pair["branches"]):
                    verdicts = Counter()
                    for seed in config["continuation_seeds"]:
                        row = table[item, index, seed]
                        generation = row["generation"]
                        contexts.add(tuple(row["context_ids"]))
                        prefix = generation["prefix_token_ids"]
                        if (prefix[:len(row["fence_ids"])] != row["fence_ids"]
                                or len(prefix) - len(row["fence_ids"]) + generation["budget"] != config["proof_budget_after_fence"]
                                or len(generation["suffix_token_ids"]) > generation["budget"]
                                or not generation["text"].startswith("</think>" + choice["text"])):
                            raise ValueError("A continuation altered the matched code or total token allowance")
                        if prover == "student" and (prefix != choice["prefix_ids"] or row["context_ids"] != pair["context_ids"]):
                            raise ValueError("The student continuation changed its exact sampled history")
                        verdicts[row["verdict"]["status"]] += 1
                    all_verdicts[prover].append(verdicts)
                    if any(verdicts[status] for status in ("timeout", "crash", "setup_error")):
                        probabilities[prover].append(None)
                    else:
                        probabilities[prover].append(verdicts["accepted"] / len(config["continuation_seeds"]))
                if len(contexts) != 1:
                    raise ValueError("Two branches were given different reasoning contexts")
            details.append({"id": item, "probabilities": probabilities, "verdicts": all_verdicts})
            if None in probabilities["student"] or None in probabilities["teacher"]:
                counts["unresolved_pairs"] += 1
                continue
            counts["resolved_pairs"] += 1
            student, teacher_values = probabilities["student"], probabilities["teacher"]
            student_difference, teacher_difference = student[1] - student[0], teacher_values[1] - teacher_values[0]
            if student_difference:
                counts["informative_for_student"] += 1
            if teacher_difference:
                counts["teacher_ranks_branches"] += 1
            if student_difference and teacher_difference:
                counts["both_rank_branches"] += 1
                counts["agree_on_rank"] += student_difference * teacher_difference > 0
            uniform = sum(student) / 2
            width = [len(choice["action_token_ids"]) for choice in pair["branches"]]
            scores["first"] += student[0]
            scores["uniform"] += uniform
            scores["shorter"] += student[width.index(min(width))] if width[0] != width[1] else uniform
            scores["teacher"] += student[teacher_values.index(max(teacher_values))] if teacher_difference else uniform
        average = {arm: value / counts["resolved_pairs"] for arm, value in scores.items()}
        result[model] = {"coverage": coverage, "contrasts": counts, "mean_student_completion_by_selector": average, "pairs": details}
    return result


def recount_unresolved_terminal_credit(root):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from grader_pilot import ACTOR
    from student_policy_rl import balanced_terminal_scale, terminal_outcomes

    source = root / "train-qwen-rl-terminal_balanced-20261203-a"
    receipt = load(source / "run-config.json")
    config = receipt["config"]
    revision = receipt["actor"]["actor_revision"]
    options = {"revision": revision, "local_files_only": True}
    try:
        generation = GenerationConfig.from_pretrained(ACTOR, **options)
    except OSError:
        generation = GenerationConfig.from_model_config(AutoConfig.from_pretrained(ACTOR, **options))
    eos = generation.eos_token_id or AutoTokenizer.from_pretrained(ACTOR, **options).eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    if None in stops or not stops:
        raise ValueError("The archived decoding stop tokens could not be reconstructed")
    episodes_path = source / "episodes.jsonl"
    updates_path = source / "updates.jsonl"
    episodes = rows(episodes_path)
    reports = rows(updates_path)
    grouped = defaultdict(list)
    for sample in episodes:
        tail = sample["generation"]["suffix_token_ids"]
        if len(tail) > config["suffix_tokens"]:
            raise ValueError("An archived policy rollout exceeded the stated proof limit")
        sample["proof_cap_hit"] = bool(tail and len(tail) == config["suffix_tokens"] and tail[-1] not in stops)
        grouped[sample["id"]].append(sample)
    if list(grouped) != receipt["train_ids"] or [report["id"] for report in reports] != receipt["train_ids"]:
        raise ValueError("The archived grouped updates and rollouts do not correspond")
    summary = {}
    for report in reports:
        cases = grouped[report["id"]]
        count = config["samples_per_group"]
        if len(cases) != count or len({row["seed"] for row in cases}) != count:
            raise ValueError("An archived update has missing or duplicate samples")
        old, _, _ = terminal_outcomes(cases, censor_unresolved=False)
        for expected, observed in zip(old, report["samples"], strict=True):
            if expected != observed["terminal_advantage"]:
                raise ValueError("The old terminal advantages were not reproduced")
        new, labels, reasons = terminal_outcomes(cases, censor_unresolved=True)
        widths = [len(row["sampled_positions"]) for row in cases]
        token_budget = config["reasoning_tokens"] + config["suffix_tokens"]
        old_scale = balanced_terminal_scale(old, widths, token_budget)
        new_scale = balanced_terminal_scale(new, widths, token_budget)
        summary[report["id"]] = {"archived_state": report["state"], "archived_advantages": old,
                                 "candidate_advantages": new, "candidate_labels": labels,
                                 "unresolved_reasons": Counter(reason for reason in reasons if reason),
                                 "archived_coefficient_mass": sum(abs(advantage) * old_scale for advantage in old),
                                 "candidate_coefficient_mass": sum(abs(advantage) * new_scale for advantage in new)}
    return {"groups": summary, "rollouts_sha256": digest(episodes_path), "updates_sha256": digest(updates_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ouro-capacity", action="store_true")
    mode.add_argument("--unassisted-train", action="store_true")
    mode.add_argument("--expanded-train", action="store_true")
    mode.add_argument("--paired-sft-coverage", action="store_true")
    mode.add_argument("--lean-subgoal-sft", action="store_true")
    mode.add_argument("--teacher-completion", action="store_true")
    mode.add_argument("--teacher-policy", action="store_true")
    mode.add_argument("--checked-hint-context", action="store_true")
    mode.add_argument("--unassisted-teacher-credit", action="store_true")
    mode.add_argument("--teacher-credit-crossover", action="store_true")
    mode.add_argument("--teacher-credit-fixed-block", action="store_true")
    mode.add_argument("--expanded-headroom", action="store_true")
    mode.add_argument("--qwen-expanded-headroom", action="store_true")
    mode.add_argument("--recovered-expanded-headroom", action="store_true")
    mode.add_argument("--expanded-sft-plan-targets", action="store_true")
    mode.add_argument("--curriculum-reward-screen", action="store_true")
    mode.add_argument("--activation-span", action="store_true")
    mode.add_argument("--unresolved-terminal-credit", action="store_true")
    mode.add_argument("--shared-state-teacher", action="store_true")
    args = parser.parse_args()
    audits = (("ouro_capacity", recount_ouro_capacity),) if args.ouro_capacity else (
        ("witness", recount_witness), ("ouro_closure", recount_ouro), ("qwen_closure", recount_qwen))
    if args.unassisted_train:
        audits = (("unassisted_train_reward", recount_unassisted_train),)
    if args.expanded_train:
        audits = (("expanded_train_reward", lambda root: recount_unassisted_train(root, expanded=True)),)
    if args.paired_sft_coverage:
        audits = (("paired_sft_coverage", compare_sft_coverage),)
    if args.lean_subgoal_sft:
        audits = (("lean_subgoal_sft", lambda root: compare_sft_coverage(root, lean_subgoal=True)),)
    if args.teacher_completion:
        audits = (("teacher_completion", recount_teacher_completion),)
    if args.teacher_policy:
        audits = (("teacher_policy_credit", recount_teacher_policy),)
    if args.checked_hint_context:
        audits = (("checked_hint_context", recount_checked_hint_context),)
    if args.unassisted_teacher_credit:
        audits = (("unassisted_teacher_credit", recount_unassisted_teacher_credit),)
    if args.teacher_credit_crossover:
        audits = (("teacher_credit_crossover", recount_teacher_credit_crossover),)
    if args.teacher_credit_fixed_block:
        audits = (("teacher_credit_fixed_block_plans", lambda root: recount_teacher_credit_crossover(root, fixed_block=True)),)
    if args.expanded_headroom:
        audits = (("expanded_generation_headroom", recount_expanded_headroom),)
    if args.qwen_expanded_headroom:
        audits = (("expanded_generation_headroom", lambda root: recount_expanded_headroom(root, models=("qwen",))),)
    if args.recovered_expanded_headroom:
        audits = (("expanded_generation_headroom", lambda root: recount_expanded_headroom(root, wider_ouro=True)),)
    if args.expanded_sft_plan_targets:
        audits = (("expanded_sft_plan_targets", recount_expanded_sft_plan_targets),)
    if args.curriculum_reward_screen:
        audits = (("curriculum_reward_screen", recount_curriculum_reward_screen),)
    if args.activation_span:
        audits = (("activation_span_patch", recount_activation_span),)
    if args.unresolved_terminal_credit:
        audits = (("unresolved_terminal_credit", recount_unresolved_terminal_credit),)
    if args.shared_state_teacher:
        audits = (("shared_state_teacher_calibration", recount_shared_state_teacher),)
    for name, recount in audits:
        print(json.dumps({name: recount(Path.cwd())}, sort_keys=True), flush=True)
