"""Check the frozen SFT students under two changes of the fresh TRAIN screen: in-sample theorems and greedy decoding.

prepare  Freeze the in-sample panel on CPU. Take theorems of the SFT training set in seed-hash order, with the
         selection rule of the fresh TRAIN screen, and replay each stored reference.
sample   Sample one student on one arm. Each attempt uses the prompt, the token caps and the verifier of the screen.
recount  Rebuild every count from the saved rows. Stop on a missing attempt or a repeated attempt.

The in-sample arms use the in-sample panel. The fresh_greedy arm uses the frozen panel of the fresh TRAIN screen.
A greedy attempt takes the most probable token at each step, so its seed does not change the output. Each row keeps
the size of the widest set of tokens that a step could choose from, and a greedy arm stops if that size is not 1.
The in-sample arms are a fit check, not a proving metric: the students saw these statements and proofs in SFT.

Before an arm samples, the script counts the SFT rows of the student in which the forced fence tokens follow the
reasoning delimiter, and it stops if a row differs. The fresh_gcd_sft_fence arm forces the fence and one space: the
Ouro tokenizer joins the last newline of the fence and the first space of the proof into one token, so the fence
alone gives a token that no Ouro SFT row holds in that position.

The screen sets the same random seed before each theorem, so one seed gives each theorem the same random numbers and
the attempts of one seed are not independent. An arm with separate_seeds gives each (seed, theorem) attempt its own
sampling seed. The row keeps the registered seed, and the sampling seed next to it. The recount gives the proofs of
each seed that start with each check word, with an exact Fisher test between the two seeds.

Peak memory in sample: one model on one GPU slice and one attempt of at most 8192 sampled tokens, as in the fresh
TRAIN screen. Each attempt goes to disk before the next attempt starts. Expected disk use: at most 35 kB for each
attempt, below 20 MB for each student.
"""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path

import fresh_train_screen as fts
from grader_pilot import read_rows, write_row
from whole_proof_sft import bands, digest_file, frozen_train, save

# The two first proof words whose counts differed most between the two seeds of the fresh TRAIN screen.
SEED_CHECK_WORDS = ("cases'", "have")


def body_digest(body):
    """Hash a Lean body without the white space at the end of each line. The indentation stays: Lean reads it."""
    lines = [line.rstrip() for line in body.strip("\n").splitlines()]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def bound_rows(root, config):
    """Read the SFT rows. Stop if a training receipt names a different input file."""
    source = root / config["in_sample_source"]
    if digest_file(source) != config["in_sample_sha256"]:
        raise ValueError("The SFT rows differ from the registered file")
    for name, field in config["in_sample_receipts"].items():
        if json.loads((root / name).read_text())[field] != config["in_sample_sha256"]:
            raise ValueError(f"{name} does not name the registered SFT rows as its training input")
    return read_rows(source)


def in_sample_cells(cells, trained):
    """Keep only the catalogue entries that the SFT training set holds."""
    return [(concept, band, [entry for entry in pool if entry["id"] in trained]) for concept, band, pool in cells]


def add_reference_digests(cases, problems, stored_body, trained):
    """Give each case the digest of its reference. Stop if the reference is not the proof of its SFT row."""
    for case in cases:
        if case["proof_id"] != trained[case["id"]]["proof_id"]:
            raise ValueError("An in-sample reference is not the proof that SFT used")
        proof = next(p for p in problems[case["id"]]["proofs"] if p["id"] == case["proof_id"])
        case["reference_body_sha256"] = body_digest(stored_body(proof["proof"]))
    return cases


def rows_with_forced_tokens(rows, delimiter, forced):
    """Count the SFT rows in which the forced tokens follow the reasoning delimiter."""
    count = 0
    for row in rows:
        start = row["target_tokens"].index(delimiter) + 1
        count += row["target_tokens"][start:start + len(forced)] == forced
    return count


def check_forced_tokens(root, source, tokenizer, prefix):
    """Stop if the tokens that inference forces after the thought differ from the tokens of an SFT row."""
    from student_policy_rl import FENCE

    if digest_file(root / source["path"]) != source["sha256"]:
        raise ValueError("The SFT rows of the student differ from the registered file")
    rows = read_rows(root / source["path"])
    delimiter, = tokenizer.encode("</think>", add_special_tokens=False)
    forced = tokenizer.encode(FENCE + prefix, add_special_tokens=False)
    check = {"forced_token_ids": forced, "sft_rows": len(rows),
             "sft_rows_with_forced_tokens": rows_with_forced_tokens(rows, delimiter, forced)}
    print(json.dumps({"fence_check": check}), flush=True)
    if check["sft_rows_with_forced_tokens"] != len(rows):
        raise RuntimeError("The forced fence tokens differ from the tokens of the SFT rows")
    return check


def fresh_panel(root, config):
    path = root / config["fresh_run"] / "cases.json"
    if digest_file(path) != config["fresh_cases_sha256"]:
        raise ValueError("The fresh panel differs from the registered panel")
    return json.loads(path.read_text())["cases"]


def panel_cases(root, run, config, name):
    if name == "fresh":
        return fresh_panel(root, config)
    panel = json.loads((run / "cases.json").read_text())
    if panel["protocol"] != config:
        raise ValueError("The in-sample panel was built under a different protocol entry")
    return panel["cases"]


def arm_cases(root, run, config, setting):
    """The cases of one arm: its panel, one concept of it if the arm names one, with the forced prefix of the arm."""
    cases = panel_cases(root, run, config, setting["panel"])
    if "concept" in setting:
        cases = [case for case in cases if case["concept"] == setting["concept"]]
    if not cases:
        raise ValueError("The arm has no case")
    return [{**case, "prefix": setting.get("case_prefix", "")} for case in cases]


def prepare(root, run, config, solver_tactics):
    import verify
    from grader_pilot import stored_body, verified_candidate
    from unassisted_train_reward_check import solver_verdict

    trained = {row["id"]: row for row in bound_rows(root, config)}
    fresh_groups = {case["group"] for case in fresh_panel(root, config)}
    catalogue = root / "graph-v1/train-catalogue-v4.csv"
    pinned = catalogue.with_suffix(".sha256").read_text().split()[0]
    problems, entries, split_digest = frozen_train(root, catalogue, pinned)
    run.mkdir(exist_ok=True)  # An arm on the fresh panel can make the run folder first.
    with (run / "screen.jsonl").open("x"):
        pass  # One writer for the in-sample panel: a second prepare stops here.
    with verify.Verifier(root / "cache/lean-runtime", run / "panel-lean") as verifier:
        def classify(statement):
            outcome, tactics = solver_verdict(verifier, statement, solver_tactics)
            return {"outcome": outcome, "tactics": tactics}

        def replay(statement, proof):
            status = verified_candidate(verifier, statement, stored_body(proof))["status"]
            if status in ("setup_error", "crash"):
                raise RuntimeError("Lean failed while it checked a stored reference")
            return status

        controls = {name: classify(statement) for name, statement, _ in fts.CONTROLS}
        save(run / "solver-controls.json", controls)
        if any(controls[name]["outcome"] != outcome for name, _, outcome in fts.CONTROLS):
            raise RuntimeError("The solver portfolio failed a known control")
        cases = fts.select_panel(problems, in_sample_cells(bands(entries), trained), set(), config, replay, classify,
                                 lambda row: write_row(run / "screen.jsonl", row))
    if any(case["id"] not in trained for case in cases) or {case["group"] for case in cases} & fresh_groups:
        raise ValueError("The in-sample panel holds a theorem outside the SFT set or a group of the fresh panel")
    add_reference_digests(cases, problems, stored_body, trained)
    save(run / "cases.json", {"protocol": config, "split_sha256": split_digest, "catalogue_sha256": pinned,
                              "sft_theorems": len(trained), "screen_sha256": digest_file(run / "screen.jsonl"),
                              "cases": cases})
    print(json.dumps({"in_sample_panel": {"groups": len(cases), "screened": len(read_rows(run / "screen.jsonl")),
                                          "sft_theorems": len(trained),
                                          "solver": Counter(case["solver"]["outcome"] for case in cases),
                                          "cases_sha256": digest_file(run / "cases.json")}}), flush=True)


def support_width(result, greedy):
    """Replace the saved supports by the size of the widest one. A greedy step has one token to choose from."""
    width = max(len(step["ids"]) for step in result.pop("supports"))
    if greedy and width != 1:
        raise RuntimeError("A greedy attempt had more than one token to choose from")
    result["widest_support"] = width
    return result


def sampling_seed(seed, case_id):
    """A sampling seed for one (seed, theorem) attempt. It is even: episode() uses it for the thought and the next
    integer for the proof, so no stream of one attempt is a stream of another attempt."""
    return 2 * int.from_bytes(hashlib.sha256(f"{seed}:{case_id}".encode()).digest()[:7], "big")


def seeded_attempt(run_episode, case, seed, separate):
    """Run one attempt. The row keeps the registered seed, and the seed that the sampler used next to it."""
    stream = sampling_seed(seed, case["id"]) if separate else seed
    return {**run_episode(case, stream), "seed": seed, "sampling_seed": stream}


def run_arm(out, arm, panel, cases, seeds, draw, log=print):
    """Write one row for each (group, seed) of the arm, then the totals of the arm."""
    with (out / "attempts.jsonl").open("x"):
        pass  # One writer for each attempts file: a second run stops here, before it adds a row.
    fts.sample_stage(out / "attempts.jsonl", arm, [(panel, case) for case in cases], seeds, draw, log)
    summary = {"groups": len(cases), **fts.tally(read_rows(out / "attempts.jsonl")),
               "attempts_sha256": digest_file(out / "attempts.jsonl")}
    save(out / "summary.json", summary)
    return summary


def sample(root, run, model, arm, protocol, config):
    import verify
    from student_policy_rl import episode

    screen = protocol["fresh_train_screen"]
    setting = config["arms"][arm]
    cases = arm_cases(root, run, config, setting)
    limits = {**protocol["student_policy_rl"], "reasoning_tokens": screen["thinking_tokens"],
              "suffix_tokens": screen["proof_tokens"], **setting["sampling"]}
    binding, actor = fts.load_student(root, model, protocol, screen)
    try:
        fence = check_forced_tokens(root, config["sft_rows"][model], actor.tokenizer, setting.get("case_prefix", ""))
        out = run / model / arm
        out.mkdir(parents=True)
        separate = setting.get("separate_seeds", False)
        save(out / "run-config.json", {"actor": binding, "slurm_job": os.environ["SLURM_JOB_ID"], "arm": arm,
                                       "groups": len(cases), "seeds": setting["seeds"], "separate_seeds": separate,
                                       "limits": limits, "fence_check": fence})
        with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
            def draw(case, seed):
                return seeded_attempt(lambda item, stream: support_width(
                    episode(actor, verifier, item, stream, limits), limits["top_k"] == 1), case, seed, separate)

            summary = run_arm(out, arm, setting["panel"], cases, setting["seeds"], draw,
                              log=lambda line: print(line, flush=True))
        print(json.dumps({model: {arm: summary}}), flush=True)
    finally:
        actor.close()


def fisher_two_sided(a, b, c, d):
    """Exact two-sided Fisher test of the table [[a, b], [c, d]]: with the row sums and the column sums fixed, the
    total probability of the tables that are no more probable than this table."""
    first, second, hits = a + b, c + d, a + c
    ways = {x: math.comb(first, x) * math.comb(second, hits - x)
            for x in range(max(0, hits - second), min(hits, first) + 1)}
    return float(Fraction(sum(value for value in ways.values() if value <= ways[a]), math.comb(first + second, hits)))


def first_line(row):
    return next((line for line in row["body"].splitlines() if line.strip()), "")


def first_word(row):
    return (first_line(row).split() or [""])[0]


def seed_dependence(rows):
    """For rows of two seeds: the proofs of each seed that start with each check word, and the Fisher test between
    the seeds. A small p shows that the first proof word depends on the seed."""
    words = {}
    for row in rows:
        words.setdefault(row["seed"], []).append(first_word(row))
    if len(words) != 2:
        return {}
    (one, first), (two, second) = sorted(words.items())
    report = {}
    for word in SEED_CHECK_WORDS:
        a, c = first.count(word), second.count(word)
        report[word] = {str(one): a, str(two): c,
                        "fisher_two_sided_p": fisher_two_sided(a, len(first) - a, c, len(second) - c)}
    return report


def proof_form(rows):
    """Describe the form of the proofs: the column of the first proof line and the first word of the proof."""
    lines = [first_line(row) for row in rows]
    return {"first_line_columns": Counter(str(len(line) - len(line.lstrip())) for line in lines),
            "first_words": Counter(first_word(row) for row in rows), "seed_dependence": seed_dependence(rows)}


def arm_report(cases, rows, in_sample):
    statuses = {}
    for row in rows:
        statuses.setdefault(row["id"], []).append(row["verdict"]["status"])
    cells, solver = {}, {}
    for case in cases:
        seen = statuses[case["id"]]
        for table, key in ((cells, f'{case["concept"]} / {case["band"]}'), (solver, case["solver"]["outcome"])):
            entry = table.setdefault(key, Counter())
            entry["groups"] += 1
            entry["attempts"] += len(seen)
            entry["accepted"] += seen.count("accepted")
            entry["groups_with_accepted"] += "accepted" in seen
    accepted = [row for row in rows if row["verdict"]["status"] == "accepted"]
    report = {"groups": len(cases), **fts.tally(rows), **proof_form(rows), "cells": cells, "solver_outcomes": solver,
              "groups_with_accepted": sorted({row["id"] for row in accepted}),
              "failure_kinds": Counter(fts.failure_kind(row["verdict"]) for row in rows
                                       if row["verdict"]["status"] != "accepted")}
    if in_sample:
        # A copy of an accepted reference has the same Lean text. A copy that Lean does not accept shows a fault
        # between generation and the verifier, or a Lean timeout.
        reference = {case["id"]: case["reference_body_sha256"] for case in cases}
        same = [row for row in rows if body_digest(row["body"]) == reference[row["id"]]]
        report["attempts_equal_to_reference"] = len(same)
        report["equal_to_reference_not_accepted"] = sum(row["verdict"]["status"] != "accepted" for row in same)
        report["accepted_and_different_from_reference"] = (len(accepted) - len(same)
                                                           + report["equal_to_reference_not_accepted"])
    return report


def recount(root, run, config):
    report = {"students": {}}
    for model in fts.MODELS:
        report["students"][model] = {}
        for arm, setting in config["arms"].items():
            out = run / model / arm
            if not (out / "summary.json").exists():
                continue
            cases = arm_cases(root, run, config, setting)
            expected = {(case["id"], seed) for case in cases for seed in setting["seeds"]}
            rows = fts.registered_rows(out / "attempts.jsonl", expected, f"{model} {arm}")
            entry = {**arm_report(cases, rows, setting["panel"] == "in_sample"),
                     "widest_support": max(row["widest_support"] for row in rows)}
            if "screen_shards" in setting:
                # The same (group, seed) attempts of the fresh TRAIN screen: the fence alone, and one seed for all theorems.
                before = []
                for shard in setting["screen_shards"]:
                    part = {(case["id"], seed) for case in cases if case["concept"] == fts.SHARDS[shard]
                            for seed in setting["seeds"]}
                    before += fts.registered_rows(root / config["fresh_run"] / model / shard / "stage-a.jsonl", part,
                                                  f"{model} screen {shard}")
                if len(before) != len(expected):
                    raise ValueError(f"{model} {arm}: the screen shards do not hold each attempt of the arm")
                entry["screen_rows"] = arm_report(cases, before, False)
            report["students"][model][arm] = entry
    return report


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    sampler = commands.add_parser("sample")
    sampler.add_argument("model", choices=fts.MODELS)
    sampler.add_argument("arm")
    commands.add_parser("recount")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["frozen_student_controls"]
    run = root / config["run"]
    if args.command == "recount":
        print(json.dumps(recount(root, run, config), ensure_ascii=False), flush=True)
        return
    import verify
    verify.HEADER += "set_option autoImplicit false\n"
    if args.command == "prepare":
        prepare(root, run, config, protocol["fresh_train_screen"]["solver_tactics"])
    elif args.arm not in config["arms"]:
        raise ValueError(f"The protocol entry has no arm {args.arm}")
    else:
        sample(root, run, args.model, args.arm, protocol, config)


if __name__ == "__main__":
    main()
