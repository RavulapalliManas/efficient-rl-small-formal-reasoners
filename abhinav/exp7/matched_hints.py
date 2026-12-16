#!/usr/bin/env python3
"""Three separate frozen-student runs with matched prompt templates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import torch
from transformers import AutoTokenizer

from rlp_pilot import PlannedOpening, tactic_prompt
from rl_curriculum import TRIES
from rl_smoke import load_student, release_cuda
from teacher_audit import Teacher, digest

ARMS = ("relevant", "neutral", "shuffled")
SEED = 6307
FILLER = ("This is the accompanying text for the current item. It has been included as part of "
          "this evaluation and belongs to the same record as the other displayed information. "
          "This is a standard entry for the current comparison and has the usual format.")


def teacher_hint(teacher, case):
    instruction = (
        "Write one short, specific mathematical hint for the next move in this Lean proof. "
        "The student sees the hypotheses and goal, and will write the Lean code. "
        "Describe the mathematical idea in English. Give no Lean code, no complete tactic, and "
        "no full proof. It is fine to name a useful mathematical fact.\n"
        "Example: Given a proof of P and Q with goal Q, a hint is: Use the second part of the conjunction.\n"
        "Return only the hint, in one sentence.\n\n"
        + json.dumps(dict(theorem=case["header"], goals=case["before"],
                          reference_tactic=case["action"]), ensure_ascii=False)
    )
    tok = teacher.tokenizer
    prompt = tok.apply_chat_template([{"role": "user", "content": instruction}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
    batch = tok(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = teacher.model.generate(**batch, do_sample=False, max_new_tokens=72,
                                        pad_token_id=tok.eos_token_id)
    text = tok.decode(output[0, batch.input_ids.shape[-1]:], skip_special_tokens=True)
    return " ".join(text.split())


def looks_usable(hint, reference):
    norm = lambda text: re.sub(r"\s+", "", text).casefold()
    return bool(hint and "```" not in hint and len(re.findall(r"[A-Za-z]{2,}", hint)) >= 5
                and norm(reference) not in norm(hint))


def neutral(tok, length):
    words = FILLER.split()
    candidates = [" ".join(words[:i]).rstrip(".,") + "." for i in range(1, len(words) + 1)]
    return min(candidates, key=lambda text: abs(len(tok.encode(text, add_special_tokens=False)) - length))


def arm_scores(rows):
    tries = [row["attempts"] for row in rows]
    return dict(states=len(rows), attempts=len(rows) * TRIES,
                accepted_openings=sum(a["actions"][0]["record"]["lean_result"] in {"changed", "accepted"}
                                      for group in tries for a in group if a["actions"]),
                accepted_proof_attempts=sum(a["solved"] for group in tries for a in group),
                proof_pass1=sum(group[0]["solved"] for group in tries),
                proof_pass4=sum(any(a["solved"] for a in group) for group in tries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    original = args.project / "abhinav/exp6/rlp-2429/inputs.json"
    receipt = json.loads(original.read_text())
    cases = receipt["cases"]
    base = Path(receipt["checkpoint"])
    if len({c["problem_id"] for c in cases}) != 64 or digest(base / "model.safetensors") != receipt["checkpoint_sha256"]:
        raise RuntimeError("The 64-state panel or SFT checkpoint changed")
    args.output.mkdir()
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    teacher = Teacher(args.project)
    pin = teacher.pin
    hints, usable = [], []
    with (args.output / "teacher-hints.jsonl").open("x") as stream:
        for i, case in enumerate(cases, 1):
            hint = teacher_hint(teacher, case)
            valid = looks_usable(hint, case["action"])
            hints.append(hint)
            usable.append(valid)
            stream.write(json.dumps(dict(problem_id=case["problem_id"], hint=hint, passes_text_check=valid),
                                    ensure_ascii=False) + "\n")
            stream.flush()
            if i % 8 == 0:
                print(json.dumps(dict(event="teacher_hints", generated=i, passed=sum(usable))), flush=True)
    del teacher
    release_cuda()
    lengths = [len(tokenizer.encode(hint, add_special_tokens=False)) for hint in hints]
    ranked = sorted(range(len(cases)), key=lambda i: (usable[i], lengths[i], i))
    donors = {}
    for a, b in zip(ranked[::2], ranked[1::2]):
        donors[a], donors[b] = b, a
    plan = []
    for i, case in enumerate(cases):
        plan.append(dict(problem_id=case["problem_id"], shuffled_from=cases[donors[i]]["problem_id"],
                         passes_text_check=usable[i] and usable[donors[i]],
                         relevant=hints[i], neutral=neutral(tokenizer, lengths[i]), shuffled=hints[donors[i]]))
    (args.output / "inputs.json").write_text(json.dumps(dict(
        source=str(original), source_sha256=digest(original), checkpoint=str(base),
        checkpoint_sha256=receipt["checkpoint_sha256"], teacher=pin,
        attempt_seed=SEED, attempts=TRIES, horizon=receipt["horizon"], plan=plan),
        ensure_ascii=False, indent=2) + "\n")
    model, params = load_student(base, None)
    model.requires_grad_(False)
    del params
    runner = PlannedOpening(args.project, args.output, tokenizer)
    results = {arm: {} for arm in ARMS}
    censored = {arm: {} for arm in ARMS}
    try:
        for arm in ARMS:
            out = args.output / arm
            out.mkdir()
            runner.reset()
            with (out / "attempts.jsonl").open("x") as stream:
                for i, (case, item) in enumerate(zip(cases, plan)):
                    pid = case["problem_id"]
                    # The same formatting function supplies a nonempty extra field to every arm.
                    text = item[arm] or neutral(tokenizer, 8)
                    prompt = tactic_prompt(tokenizer, case["prompt"], text)
                    try:
                        if len(prompt) > 2048:
                            raise ValueError("prompt_limit")
                        outcome = runner.compare(model, case, {arm: prompt}, SEED + (i+1)*16)[arm]
                    except (TimeoutError, EOFError, ValueError) as error:
                        if isinstance(error, ValueError) and str(error) != "prompt_limit":
                            raise
                        runner.reset()
                        censored[arm][pid] = str(error) or type(error).__name__
                        row = dict(problem_id=pid, hint=text, censored=censored[arm][pid])
                    else:
                        for attempt in outcome:
                            for action in attempt["actions"]:
                                action.pop("prompt_ids")
                                action.pop("action_ids")
                        row = dict(problem_id=pid, hint=text, attempts=outcome)
                        results[arm][pid] = row
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    if (i+1) % 8 == 0:
                        print(json.dumps(dict(event="arm_progress", arm=arm, processed=i+1,
                                              **arm_scores(list(results[arm].values())))), flush=True)
            (out / "summary.json").write_text(json.dumps(arm_scores(list(results[arm].values())), indent=2) + "\n")
    finally:
        runner.resources.close()
    common = set.intersection(*(set(rows) for rows in results.values()))
    screened = {r["problem_id"] for r in plan if r["passes_text_check"]}
    summary = dict(selected=len(cases), paired=len(common), censored=censored,
                   paired_scores={arm: arm_scores([rows[pid] for pid in sorted(common)]) for arm, rows in results.items()},
                   screened_scores={arm: arm_scores([rows[pid] for pid in sorted(common & screened)])
                                    for arm, rows in results.items()})
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(dict(event="complete", **summary)), flush=True)


if __name__ == "__main__":
    main()
