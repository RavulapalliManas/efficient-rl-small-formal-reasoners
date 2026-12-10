"""Compare teacher branch choices with longer, independently sampled Lean outcomes."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import statistics

from collect_progress import complete_body
from grade_choices import rank_prompt
from grader_pilot import ACTOR, ALTERNATE_TEACHER, Generator, problem_prompt, read_rows, split_thought, verified_candidate, write_row
import verify
from whole_proof_sft import digest_file, save


ARMS = ("decision_1", "decision_2")
REPLAY_FAILURES = {"setup_error", "crash"}


def load_pair_inputs(root, config, adapter):
    pairs, skipped, input_hashes = [], {}, {}
    for value_name, anchor_name in config["sources"].items():
        source, anchors = root / value_name, root / anchor_name
        receipt = json.loads((source / "run-config.json").read_text())
        if receipt["actor"]["adapter_sha256"] != digest_file(adapter / "adapter_model.safetensors"):
            raise ValueError("Archived choices use a different student adapter")
        for name in ("anchor-manifest.json", "thoughts.jsonl"):
            if digest_file(anchors / name) != receipt["source_sha256"][name]:
                raise ValueError(f"Archived choice inputs changed at {name}")
        by_case = {row["id"]: row for row in json.loads((anchors / "anchor-manifest.json").read_text())["cases"]}
        thoughts = {row["id"]: row["generation"] for row in read_rows(anchors / "thoughts.jsonl") if row["closed"]}
        measurements, values = source / "measurements.jsonl", source / "values.jsonl"
        input_hashes[value_name] = {p.name: digest_file(p) for p in (measurements, values)}
        by_measurement = defaultdict(list)
        for row in read_rows(measurements):
            by_measurement[row["id"], row["arm"]].append(row)
        for value in read_rows(values):
            item = value["id"]
            scores = value["scores"]
            if any(scores[arm]["source"] == "verified_terminal" for arm in ARMS):
                skipped[item] = "contains_a_verified_terminal_decision"
                continue
            source_rows = {arm: by_measurement[item, arm] for arm in ("anchor", *ARMS)}
            if not all(source_rows.values()):
                raise ValueError(f"Archived measurements omit a decision on {item}")
            thought = thoughts[item]
            context = thought["prompt_token_ids"] + thought["token_ids"][:thought["thought_tokens"]]
            choices = {arm: records[0]["decision"] for arm, records in source_rows.items()}
            base = choices["anchor"]
            for arm, records in source_rows.items():
                if (any(row["context_token_ids"] != context or row["decision"] != choices[arm] for row in records)
                        or len(records) != scores[arm]["attempts"]
                        or sum(row["verdict"]["status"] == "accepted" for row in records) != scores[arm]["accepted"]):
                    raise ValueError(f"Archived continuation evidence does not bind to {item}/{arm}")
                if not choices[arm]["text"].startswith(base["text"]):
                    raise ValueError(f"Decision text diverges from the common anchor on {item}")
            case = by_case[item]
            if case["group"] != value["group"]:
                raise ValueError("Archived value labels have a different theorem group")
            pairs.append({"case": case, "choices": choices, "context_ids": context, "reasoning": split_thought(thought["text"])[0],
                          "historical": {arm: scores[arm]["value"] for arm in ARMS}})
    if not pairs or len({pair["case"]["group"] for pair in pairs}) != len(pairs):
        raise ValueError("The teacher comparison needs distinct theorem groups")
    return pairs, skipped, input_hashes


def choice_prompt(pair, order):
    case = pair["case"]
    anchor = pair["choices"]["anchor"]["text"]
    return (
        "Which proposed Lean proof block is more likely to let the same small prover finish the original theorem "
        "under a fixed continuation budget? Choose A or B based on the remaining mathematical obligations.\n"
        f"Original goal:\n```lean\ntheorem pilot {case['statement']} := by\n```\n"
        f"Shared planning text:\n{pair['reasoning'][-1800:]}\nShared Lean prefix:{anchor}\n```\n"
        f"Lean goals at the shared prefix:\n{json.dumps(case['prefix_state']['goals'], ensure_ascii=False)}\n"
        + "\n".join(f"{label}.\n```lean\n{pair['choices'][arm]['text'][len(anchor):]}\n```"
                    for label, arm in zip("AB", order, strict=True))
        + "\nChoose A or B."
    )


def same_choice(orders):
    return orders[0] if orders[0] == orders[1] else None


def collect_teacher_choices(run, pairs, versions):
    choices = defaultdict(dict)
    for name, revision in versions.items():
        teacher = Generator(name, revision)
        try:
            for pair in pairs:
                item = pair["case"]["id"]
                verdicts = []
                for order in (ARMS, ARMS[::-1]):
                    prompt = choice_prompt(pair, order)
                    selected, scores = rank_prompt(teacher, prompt, "AB")
                    verdicts.append(order["AB".index(selected)])
                    write_row(run / "teacher-choices.jsonl", {"id": item, "model": name, "revision": revision,
                              "order": order, "selected": selected, "decision": verdicts[-1], "scores": scores, "prompt": prompt})
                choices[item][name] = same_choice(verdicts)
        finally:
            teacher.close()
        print(json.dumps({"rated_by": name, "theorem_groups": len(pairs)}), flush=True)
    return choices


def preferred(scores):
    return max(scores, key=scores.get) if scores[ARMS[0]] != scores[ARMS[1]] else None


def collect_outcomes(root, run, pairs, choices, adapter, revision, config):
    verify.HEADER += "set_option autoImplicit false\n"
    actor = Generator(ACTOR, revision, adapter=adapter)
    records = []
    try:
        with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            for pair in pairs:
                case, blocks = pair["case"], pair["choices"]
                local, counts, lengths = {}, {}, {}
                infrastructure_failure = False
                for arm in ARMS:
                    block = blocks[arm]
                    lengths[arm] = len(block["action_token_ids"])
                    state = verifier.state(case["statement"], complete_body("</think>" + block["text"]))
                    local[arm] = state["status"]
                    counts[arm] = 0
                    infrastructure_failure |= state["status"] in REPLAY_FAILURES
                    for seed in config["continuation_seeds"]:
                        roll, = actor.generate_lean_suffixes(pair["context_ids"], [block["text"]], config["continuation_tokens"], seed,
                                                            proof_prefix_token_ids=[block["prefix_ids"]])
                        if not roll["text"].startswith("</think>" + block["text"]):
                            raise ValueError("The new continuation changed its committed decision")
                        result = verified_candidate(verifier, case["statement"], complete_body(roll["text"]))
                        counts[arm] += result["status"] == "accepted"
                        infrastructure_failure |= result["status"] in REPLAY_FAILURES
                        write_row(run / "fresh-continuations.jsonl", {"id": case["id"], "group": case["group"],
                                  "arm": arm, "generation": roll, "local_check": state, "verdict": result})
                selected = {"uniform": None, "first": ARMS[0], "shorter": preferred({arm: -n for arm, n in lengths.items()}),
                            "lean_local": preferred({arm: status == "state" for arm, status in local.items()}), **choices[case["id"]]}
                record = {"id": case["id"], "group": case["group"], "local": local, "selected": selected,
                          "raw_counts": counts, "infrastructure_failure": infrastructure_failure, "historical": pair["historical"],
                          "fresh": {arm: n / len(config["continuation_seeds"]) for arm, n in counts.items()}}
                records.append(record)
                write_row(run / "group-results.jsonl", record)
                print(json.dumps(record), flush=True)
    finally:
        actor.close()
    return records


def summarize(records, label):
    valid = [row for row in records if not row["infrastructure_failure"]]
    informative = [row for row in valid if preferred(row[label]) is not None]
    policies = {}
    for rule in records[0]["selected"]:
        choices = [row for row in informative if row["selected"][rule] is not None]
        utility = [row[label][row["selected"][rule]] if row["selected"][rule] is not None
                   else statistics.mean(row[label].values()) for row in valid]
        policies[rule] = {"mean_completion": statistics.mean(utility) if utility else None,
                          "choices_on_informative": len(choices),
                          "correct_on_informative": sum(row["selected"][rule] == preferred(row[label]) for row in choices)}
    return {"groups": len(valid), "informative_groups": len(informative), "policies": policies}


def compare_teacher_completion(root, config, sources, versions, adapter):
    archive = root / "train-teacher-branch-progress-20261203-a"
    source = json.loads((archive / "run-config.json").read_text())
    pairs, skipped, input_hashes = load_pair_inputs(root, sources, adapter)
    records = read_rows(archive / "group-results.jsonl")
    if (source["input_hashes"] != input_hashes or source["skipped"] != skipped
            or source["eligible"] != [pair["case"]["id"] for pair in pairs]
            or [row["id"] for row in records] != source["eligible"]):
        raise ValueError("The alternate prover must use the frozen teacher-choice cohort")
    model = config["model"]
    revision = versions[model]
    if source["teachers"].get(model) != revision:
        raise ValueError("The alternate prover revision differs from the archived teacher")
    run = root / "train-teacher-branch-completion-20261203-a"
    run.mkdir()
    save(run / "run-config.json", {"slurm_job": os.environ["SLURM_JOB_ID"], "protocol": config,
         "revision": revision, "source_hashes": {name: digest_file(archive / name) for name in
             ("run-config.json", "group-results.jsonl", "fresh-continuations.jsonl")}, "input_hashes": input_hashes})
    actor = Generator(model, revision)
    checks = Counter()
    seconds = 0.0
    observed = []
    try:
        verify.HEADER += "set_option autoImplicit false\n"
        with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            for pair, previous in zip(pairs, records, strict=True):
                case = pair["case"]
                prompt = problem_prompt(case["statement"])
                rendered = actor.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                               add_generation_prompt=True, enable_thinking=True)
                opening = "" if rendered.rstrip().endswith("<think>") else "<think>\n"
                context = actor.tokenizer.encode(rendered + opening + pair["reasoning"].removeprefix("<think>").lstrip()
                                                 + "\n</think>", add_special_tokens=False)
                prefixes = [pair["choices"][arm]["text"] for arm in ARMS]
                counts = {arm: 0 for arm in ARMS}
                infrastructure_failure = previous["infrastructure_failure"]
                for seed in config["seeds"]:
                    for arm, prefix in zip(ARMS, prefixes, strict=True):
                        roll, = actor.generate_lean_suffixes(context, [prefix], config["proof_tokens"], seed)
                        seconds += roll["batch_gpu_seconds"]
                        if not roll["text"].startswith("</think>" + prefix):
                            raise ValueError("The alternate prover changed a committed student prefix")
                        verdict = verified_candidate(verifier, case["statement"], complete_body(roll["text"]))
                        status = verdict["status"]
                        counts[arm] += status == "accepted"
                        checks[status] += 1
                        infrastructure_failure |= status in REPLAY_FAILURES
                        write_row(run / "continuations.jsonl", {"id": case["id"], "group": case["group"],
                                  "arm": arm, "context_token_ids": context, "generation": roll, "verdict": verdict})
                selected = {**previous["selected"], "teacher_completion": None if infrastructure_failure else preferred(counts)}
                result = {**previous, "selected": selected, "infrastructure_failure": infrastructure_failure,
                          "teacher_completion_counts": counts}
                observed.append(result)
                write_row(run / "group-results.jsonl", result)
                print(json.dumps({"id": case["id"], "counts": counts, "selected": selected["teacher_completion"]}), flush=True)
    finally:
        actor.close()
    report = {"groups": len(observed), "teacher_completion_verdicts": checks, "teacher_generation_seconds": seconds,
              "teacher_untied_groups": sum(row["selected"]["teacher_completion"] is not None for row in observed),
              "student_historical": summarize(observed, "historical"), "student_fresh": summarize(observed, "fresh")}
    save(run / "summary.json", report)
    print(json.dumps(report), flush=True)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--completion", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    run = root / "train-teacher-branch-progress-20261203-a"
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["teacher_branch_progress"]
    versions = json.loads((root / "model-revisions.json").read_text())
    adapter = root / "sft-20261203-a/adapter"
    if args.completion:
        compare_teacher_completion(root, protocol["teacher_branch_completion"], config, versions, adapter)
        return
    extra = json.loads((root / "qwen-teacher-weight-receipt.json").read_text())
    if extra["model"] != ALTERNATE_TEACHER:
        raise ValueError("The alternative teacher receipt has the wrong model")
    versions[ALTERNATE_TEACHER] = extra["revision"]
    teachers = {name: versions[name] for name in config["teacher_models"]}
    pairs, skipped, input_hashes = load_pair_inputs(root, config, adapter)
    run.mkdir()
    save(run / "run-config.json", {"slurm_job": os.environ["SLURM_JOB_ID"], "protocol": config, "teachers": teachers,
         "student_revision": versions[ACTOR], "adapter_sha256": digest_file(adapter / "adapter_model.safetensors"),
         "input_hashes": input_hashes, "eligible": [pair["case"]["id"] for pair in pairs], "skipped": skipped})
    choices = collect_teacher_choices(run, pairs, teachers)
    records = collect_outcomes(root, run, pairs, choices, adapter, versions[ACTOR], config)
    results = {label: summarize(records, label) for label in ("historical", "fresh")}
    save(run / "summary.json", results)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
