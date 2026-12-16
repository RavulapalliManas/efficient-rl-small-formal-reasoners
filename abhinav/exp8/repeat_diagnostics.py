#!/usr/bin/env python3
"""Repeat Exp 6 and Exp 7 using the original Exp 3 SFT student."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from matched_hints import arm_scores
from rlp_pilot import PlannedOpening, sample_thought, summarize, tactic_like, tactic_prompt
from teacher_audit import digest


class TextTokenizer:
    """Keep the Exp 3 non-thinking chat template for all student prompts."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **kwargs, enable_thinking=False, return_dict=False)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def short_attempts(attempts):
    for attempt in attempts:
        for move in attempt["actions"]:
            move.pop("prompt_ids")
            move.pop("action_ids")
    return attempts


def run_hints(model, tok, runner, cases, frozen, out):
    arms = ("relevant", "neutral", "shuffled")
    by_arm = {arm: {} for arm in arms}
    out.mkdir()
    for arm in arms:
        target = out / arm
        target.mkdir()
        runner.reset()
        with (target / "attempts.jsonl").open("x") as stream:
            for i, (case, given) in enumerate(zip(cases, frozen["plan"])):
                pid = case["problem_id"]
                text = given[arm]
                prompt = tactic_prompt(tok, case["prompt"], text)
                row = dict(problem_id=pid, hint=text)
                try:
                    if len(prompt) > 2048:
                        row["censored"] = "prompt_limit"
                    else:
                        attempts = runner.compare(model, case, {arm: prompt}, frozen["attempt_seed"] + (i+1)*16)[arm]
                        row["attempts"] = short_attempts(attempts)
                        by_arm[arm][pid] = row
                except (TimeoutError, EOFError) as error:
                    row["censored"] = type(error).__name__
                    runner.reset()
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if (i+1) % 8 == 0:
                    print(json.dumps(dict(event="hint_progress", arm=arm, processed=i+1)), flush=True)
    common = set.intersection(*(set(rows) for rows in by_arm.values()))
    save(out / "summary.json", dict(selected=len(cases), paired=len(common),
                                    paired_scores={arm: arm_scores([rs[p] for p in sorted(common)])
                                                   for arm, rs in by_arm.items()}))


def target_score(model, prompt, target):
    # Read text logits directly, with positions that are independent of any
    # generation call that preceded this scoring pass.
    ids = torch.tensor([prompt + target], device="cuda")
    positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model.language_model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                            position_ids=positions, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[:, -len(target)-1:-1]).float()[0]
        wanted = ids[0, -len(target):]
        score = logits.log_softmax(-1).gather(1, wanted[:, None]).sum()
    if not torch.isfinite(score):
        raise RuntimeError("Non-finite hidden-tactic score")
    return float(score)


def run_rlp(model, tok, runner, cases, seed, out, saved_thoughts=None):
    out.mkdir()
    if saved_thoughts:
        previous = read(saved_thoughts)
        if [r["problem_id"] for r in previous] != [c["problem_id"] for c in cases]:
            raise RuntimeError("Saved thought IDs differ from the frozen panel")
        thoughts = [r["thought"] for r in previous]
    else:
        thoughts = [sample_thought(model, tok, case, seed+i) for i, case in enumerate(cases)]
    ranked = sorted(range(len(cases)), key=lambda i: (not thoughts[i], len(tok.encode(thoughts[i])), i))
    donors = {}
    for a, b in zip(ranked[::2], ranked[1::2]):
        donors[a], donors[b] = b, a
    save(out / "thoughts.json", [dict(problem_id=case["problem_id"], thought=thought)
                                 for case, thought in zip(cases, thoughts)])
    rows = []
    runner.reset()
    with (out / "attempts.jsonl").open("x") as stream:
        for i, case in enumerate(cases):
            if i and i % 8 == 0:
                runner.reset()
            text = dict(no_thought="", generated=thoughts[i], shuffled=thoughts[donors[i]])
            prompts = {arm: tactic_prompt(tok, case["prompt"], hint) for arm, hint in text.items()}
            target = tok.encode(case["action"], add_special_tokens=False)
            normalized = lambda line: re.sub(r"\s+", "", line)
            row = dict(problem_id=case["problem_id"], thought_donor=cases[donors[i]]["problem_id"], thoughts=text,
                       reference_spelled_out=normalized(case["action"]) in normalized(thoughts[i]),
                       tactic_like=tactic_like(thoughts[i]))
            try:
                if max(map(len, prompts.values())) > 2048 or not target:
                    row["censored"] = "token_limit"
                else:
                    scores = {arm: target_score(model, prompt, target) for arm, prompt in prompts.items()}
                    outcomes = runner.compare(model, case, prompts, seed+i*32)
                    row["arms"] = {arm: dict(
                        score=scores[arm], reward=scores[arm]-scores["no_thought"],
                        next_move_accepted=sum(a["actions"][0]["record"]["lean_result"] in {"changed","accepted"}
                                               for a in attempts if a["actions"]),
                        attempts=short_attempts(attempts)) for arm, attempts in outcomes.items()}
            except (TimeoutError, EOFError) as error:
                row["censored"] = type(error).__name__
                runner.reset()
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if (i+1) % 8 == 0:
                print(json.dumps(dict(event="rlp_progress", processed=i+1)), flush=True)
    save(out / "summary.json", summarize(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rlp-only", action="store_true")
    p.add_argument("--saved-thoughts", type=Path)
    args = p.parse_args()
    root = args.project / "abhinav"
    exp6 = root / "exp6/rlp-2429/inputs.json"
    exp7 = root / "exp7/hints-2430/inputs.json"
    baseline = root / "exp3/run-2313/student/final"
    cases, plan = read(exp6), read(exp7)
    if (digest(exp6) != plan["source_sha256"]
            or [r["problem_id"] for r in cases["cases"]] != [r["problem_id"] for r in plan["plan"]]
            or len({r["problem_id"] for r in cases["cases"]}) != 64):
        raise RuntimeError("Exp 6 and Exp 7 panel mismatch")
    args.output.mkdir()
    save(args.output / "inputs.json", dict(checkpoint=str(baseline),
         weights_sha256=digest(baseline / "model.safetensors"),
         exp6_sha256=digest(exp6), exp7_sha256=digest(exp7), states=64))
    tok = AutoTokenizer.from_pretrained(baseline, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForMultimodalLM.from_pretrained(baseline, dtype=torch.bfloat16, device_map="cuda:0",
                                                     local_files_only=True).eval()
    model.requires_grad_(False)
    tok = TextTokenizer(tok)
    runner = PlannedOpening(args.project, args.output, tok)
    try:
        if not args.rlp_only:
            run_hints(model, tok, runner, cases["cases"], plan, args.output / "exp7_hints")
        run_rlp(model, tok, runner, cases["cases"], cases["seed"], args.output / "exp6_rlp",
                args.saved_thoughts)
    finally:
        runner.resources.close()


if __name__ == "__main__":
    main()
