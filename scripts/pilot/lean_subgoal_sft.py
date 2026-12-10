"""Prepare paired native-thinking supervision from the same verified Lean proofs."""

from collections import Counter
import json
import os
from pathlib import Path
import re
import textwrap

from transformers import AutoTokenizer

from grader_pilot import ACTOR, read_rows, stored_body, write_row
from ouro_dev import checkpoint
import verify
from whole_proof_sft import digest_file, frozen_train, save


def state_parts(result):
    targets, facts = [], []
    active_goal = None
    for state in result.get("goals", []):
        for line in state.splitlines():
            if line.startswith("⊢ "):
                active_goal = line[2:]
                targets.append(active_goal)
            elif active_goal is not None and line.startswith(" ") and line.strip():
                active_goal += " " + line.strip()
                targets[-1] = active_goal
            else:
                active_goal = None
                if re.match(r"^[^\s:]+(?: [^\s:]+)* : \S", line):
                    facts.append(line)
    return tuple(targets), tuple(facts)


def proof_boundaries(body, limit):
    lines = textwrap.dedent(body).strip("\n").splitlines()
    boundaries = [index for index, line in enumerate(lines) if line and not line[0].isspace()
                  and not line.startswith(("--", "/-"))]
    for index in boundaries[1:limit + 1]:
        yield "\n".join(lines[:index]).rstrip() + "\n"


def describe_transition(initial, subsequent):
    original_goals, original_facts = state_parts(initial)
    goals, facts = state_parts(subsequent)
    if not original_goals or not goals:
        return None
    new_facts = [fact for fact in facts if fact not in original_facts] if len(goals) == 1 else []
    if goals == original_goals and not new_facts:
        return None
    if len(goals) > 3 or len(new_facts) > 3:
        return None
    goals_text = "\n".join(f"- `{goal}`" for goal in goals)
    if new_facts:
        facts_text = "\n".join(f"- `{fact}`" for fact in new_facts)
        plan = f"Reach a proof state with these local declarations.\n{facts_text}\nThen close the remaining Lean goal.\n{goals_text}"
    else:
        plan = f"Reduce the initial theorem to these Lean goals, then prove each of them.\n{goals_text}"
    if "</think>" in plan or "```" in plan:
        return None
    return plan


def replace_plan(row, tokenizer, body, plan, config, fit_context):
    delimiter, = tokenizer.encode("</think>", add_special_tokens=False)
    old = row["target_tokens"]
    if old.count(delimiter) != 1 or old[-1] != tokenizer.eos_token_id:
        return None, "archive_boundary_mismatch"
    boundary = old.index(delimiter)
    tail = old[boundary:]
    decode = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if tokenizer.decode(tail[:-1], **decode) != f"</think>\n\n```lean\n{body}\n```":
        return None, "archive_lean_text_mismatch"
    replacement = tokenizer.encode(plan + "\n", add_special_tokens=False)
    if (len(replacement) > config["max_plan_tokens"]
            or len(row["prefix_tokens"]) + len(replacement) + len(tail) > fit_context):
        return None, "paired_token_limit"
    if tokenizer.decode(replacement, **decode) != plan + "\n" or delimiter in replacement:
        return None, "plan_roundtrip_mismatch"
    return {**row, "target_tokens": replacement + tail}, None


def archived_fit(path):
    receipt = json.loads((path / "sft-input-receipt.json").read_text())
    fit = json.loads((path / "sft-summary.json").read_text())
    config = json.loads((path / "run-config.json").read_text())["protocol"]
    data = path / "sft-train.jsonl"
    if digest_file(data) != receipt["sha256"] or receipt["sha256"] != fit["sft_input_sha256"]:
        raise ValueError("The source rows changed after fitting")
    examples = read_rows(data)
    if len(examples) != 576 or len({row["group"] for row in examples}) != 576 or len(examples) != fit["rows"]:
        raise ValueError("The prepared arm needs the entire paired 576-group cohort")
    return examples, receipt, fit, config


def prepare(root, run, config):
    catalogue = root / "graph-v1/train-catalogue-v4.csv"
    expected = catalogue.with_suffix(".sha256").read_text().split()[0]
    problems, _, train_digest = frozen_train(root, catalogue, expected)
    qwen, qwen_source, qwen_fit, qwen_config = archived_fit(root / "sft-expanded-20261203-a")
    ouro, ouro_source, ouro_fit, ouro_config = archived_fit(root / "ouro-sft-expanded-20261203-a")
    source, release = checkpoint(root)
    if (qwen_source["train_digest"] != train_digest or ouro_source["train_digest"] != train_digest
            or ouro_source["qwen_rows_sha256"] != qwen_source["sha256"] or ouro_fit["revision"] != release["revision"]):
        raise ValueError("The matched cohort and model provenance disagree")
    tokenizer_qwen = AutoTokenizer.from_pretrained(ACTOR, revision=qwen_fit["revision"], local_files_only=True)
    tokenizer_ouro = AutoTokenizer.from_pretrained(source, local_files_only=True)
    panel = root / "train-unassisted-reward-check-expanded-20261203-a/cases.json"
    excluded = {row["group"] for row in json.loads(panel.read_text())["cases"]}
    if excluded & {row["group"] for row in qwen}:
        raise ValueError("The training rows overlap the existing reward panel")
    models = {"qwen": (qwen_source, qwen_fit, qwen_config), "ouro": (ouro_source, ouro_fit, ouro_config)}
    for (model, (receipt, fit, training)), tokenizer in zip(models.items(), (tokenizer_qwen, tokenizer_ouro), strict=True):
        path = run / model
        path.mkdir()
        delimiter, = tokenizer.encode("</think>", add_special_tokens=False)
        save(path / "input-config.json", {"training": training, "revision": fit["revision"],
             "archived_rows_sha256": receipt["sha256"], "expected_optimizer_steps": fit["optimizer_steps"],
             "thinking_delimiter": delimiter})
    counts = Counter()
    delta = Counter()
    verify.HEADER += "set_option autoImplicit false\n"
    with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
        for a, b in zip(qwen, ouro, strict=True):
            for field in ("id", "group", "proof_id", "concept", "band"):
                if a[field] != b[field]:
                    raise ValueError("The training rows are out of correspondence")
            item = problems[a["id"]]
            if a["group"] != item["group"]:
                raise ValueError("The reference proof is from a different TRAIN group")
            body = stored_body(next(p["proof"] for p in item["proofs"] if p["id"] == a["proof_id"]))
            initial = verifier.state(item["statement"])
            if initial["status"] in ("setup_error", "crash"):
                raise RuntimeError("Lean could not read the initial reference state")
            revised = None
            reason = "no_supported_transition"
            for prefix in proof_boundaries(body, config["boundary_limit"]):
                subsequent = verifier.state(item["statement"], prefix)
                if subsequent["status"] in ("setup_error", "crash"):
                    raise RuntimeError("Lean could not read a reference proof prefix")
                plan = describe_transition(initial, subsequent)
                if plan is None:
                    continue
                updated_qwen, qwen_failure = replace_plan(a, tokenizer_qwen, body, plan, config, qwen_config["train_context_tokens"])
                updated_ouro, ouro_failure = replace_plan(b, tokenizer_ouro, body, plan, config, ouro_config["train_context_tokens"])
                if updated_qwen is None or updated_ouro is None:
                    reason = qwen_failure or ouro_failure
                    continue
                verdict = verifier.check(item["statement"], body)
                if verdict["status"] != "accepted":
                    raise ValueError("A selected reference proof no longer verifies")
                write_row(run / "verified-plans.jsonl", {"id": a["id"], "group": a["group"], "proof_id": a["proof_id"],
                          "statement": item["statement"], "prefix": prefix, "plan": plan, "initial": initial,
                          "subsequent": subsequent, "full_proof": verdict})
                revised, reason = (updated_qwen, updated_ouro), "verified_transition"
                break
            counts[a["concept"], a["band"], reason] += 1
            revision_pair = revised if revised is not None else (a, b)
            for model, old, new in zip(models, (a, b), revision_pair, strict=True):
                write_row(run / model / "sft-train.jsonl", new)
                delta[model] += len(new["target_tokens"]) - len(old["target_tokens"])
    paths = {model: run / model / "sft-train.jsonl" for model in models}
    bound = {model: digest_file(path) for model, path in paths.items()}
    for model, path in paths.items():
        save(path.parent / "sft-input-receipt.json", {"sha256": bound[model], "train_digest": train_digest,
             "source_rows_sha256": models[model][0]["sha256"], "selected_groups": len(qwen),
             "qwen_rows_sha256": bound["qwen"], "slurm_job": os.environ["SLURM_JOB_ID"]})
    summary = {"rows": len(qwen), "counts": [{"concept": concept, "band": band, "status": status, "rows": n}
               for (concept, band, status), n in sorted(counts.items())], "added_target_tokens": dict(delta),
               "panel_sha256": digest_file(panel), "rows_sha256": bound}
    save(run / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    directory = Path.cwd()
    specification = json.loads(Path(__file__).with_name("protocol.json").read_text())["lean_subgoal_sft"]
    output = directory / "sft-lean-subgoal-20261203-b"
    output.mkdir()
    save(output / "run-config.json", {"protocol": specification, "slurm_job": os.environ["SLURM_JOB_ID"]})
    prepare(directory, output, specification)
