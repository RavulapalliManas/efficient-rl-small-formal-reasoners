#!/usr/bin/env python3
"""Compare repairing the same failed Lean move with and without a teacher hint."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from rl_smoke import load_student, release_cuda, sample_groups
from teacher_audit import Lean, Teacher, digest, verified_cases

SEED = 4810
PANEL = 24


def sample_repairs(model, tokenizer, lean, check, case, failed, hint, seed):
    from rl_components.observations import render_observation

    task = {"kind": "whole", "header": case["header"], "given": ""}
    record = failed["record"]
    error = (record["lean_error"] or "")[:600]
    hint_note = "\n\nOptional teacher hint: " + " ".join(hint.split())
    for omit in range(len(case["prefix"]) + 1):
        prompt = render_observation(task, case["prefix"], case["before"], error,
                                    [record["action"]], 16 - case["step"], 1, omit=omit)
        tokens = tokenizer.apply_chat_template([{"role": "user", "content": prompt + hint_note}],
                                              tokenize=True, add_generation_prompt=True)
        if len(tokens) <= 2048:
            break
    else:
        return None
    arms = {}
    for name, suffix in (("lean_error", ""), ("lean_error_and_hint", hint_note)):
        trials = sample_groups(model, tokenizer, lean, check, [{**case, "prompt": prompt + suffix}], seed)[0]
        arms[name] = [{key: row[key] for key in ("generated", "record", "terminal")} for row in trials]
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    base = args.project / "full-train/student/final"
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    cases = list(verified_cases(args.project, "sft_val.jsonl", PANEL))
    lean = Lean(args.project, args.output)
    try:
        check = Lean(args.project, args.output)
        try:
            model, params = load_student(base, None)
            starters = sample_groups(model, tokenizer, lean, check, cases, SEED)
            del model, params
            release_cuda()
            teacher = Teacher(args.project)
            feedback = []
            with (args.output / "feedback.jsonl").open("x") as raw:
                for case, group in zip(cases, starters):
                    failed = next((row for row in group if row["record"]["lean_result"] == "rejected"), None)
                    if failed is not None:
                        scored = teacher.judge(failed["record"])
                        judgment = scored["judgment"] or {}
                        hint = (judgment.get("hint") or "").strip()
                        usable = judgment.get("confidence") in {"high", "medium"} and 0 < len(hint) <= 240
                        feedback.append((case, failed, hint if usable else None))
                        raw.write(json.dumps(dict(problem_id=case["problem_id"], record=failed["record"],
                                                  usable=usable, **scored), ensure_ascii=False) + "\n")
                        raw.flush()
            pin = teacher.pin
            del teacher
            release_cuda()
            model, params = load_student(base, None)
            counts = {key: dict(valid_first=0, valid_within_four=0, solved_first=0, solved_within_four=0)
                      for key in ("lean_error", "lean_error_and_hint")}
            paired = 0
            with (args.output / "repairs.jsonl").open("x") as raw:
                for i, (case, failed, hint) in enumerate(feedback):
                    if not hint:
                        continue
                    arms = sample_repairs(model, tokenizer, lean, check, case, failed, hint, SEED + PANEL + i)
                    if arms is None:
                        continue
                    paired += 1
                    for name, trials in arms.items():
                        valid = [t["record"]["lean_result"] in {"changed", "accepted"} for t in trials]
                        solved = [bool(t["terminal"]) for t in trials]
                        for key, value in zip(counts[name], (valid[0], any(valid), solved[0], any(solved))):
                            counts[name][key] += value
                    raw.write(json.dumps(dict(problem_id=case["problem_id"], hint=hint, arms=arms),
                                         ensure_ascii=False) + "\n")
                    raw.flush()
        finally:
            check.close(check.repl)
    finally:
        lean.close(lean.repl)
    result = dict(panel=len(cases), states_with_student_rejection=len(feedback),
                  usable_hints=sum(hint is not None for _, _, hint in feedback), paired=paired,
                  counts=counts, teacher=pin, checkpoint=str(base), checkpoint_sha256=digest(base / "model.safetensors"),
                  cases=[dict(problem_id=row["problem_id"], step=row["step"], proof_id=row["proof_id"]) for row in cases])
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
