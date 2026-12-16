#!/usr/bin/env python3
"""Frozen SFT diagnostic for an RLP reward on hidden Lean tactics."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import statistics

import torch
from transformers import AutoTokenizer

from grpo_curriculum import token_logprobs
from rl_curriculum import Rollouts, TRIES
from rl_smoke import load_student
from teacher_audit import digest, verified_cases

N = 64
SEED = 6307
HORIZON = 5
ARMS = ("no_thought", "generated", "shuffled")


def chat(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=True, add_generation_prompt=True)


def thought_prompt(case):
    # The target lives in a separate field and is never interpolated here.
    return ("Explain the next mathematical idea in one short English sentence. Format the answer "
            "like these examples.\n\n"
            "Given h : P ∧ Q, goal Q\nIdea: The second part of h is exactly the goal.\n\n"
            "Given n > 0, goal 1 ≤ n\nIdea: A positive natural number is at least one.\n\n"
            f"Theorem: {case['header']}\n"
            + "Proof so far:\n" + ("\n".join(case["prefix"][-2:]) or "(none)") + "\n"
            + "Current Lean goals:\n" + "\n\n".join(case["before"])
            + "\n\nExplain one mathematical idea for these goals in plain English.")


def sample_thought(model, tokenizer, case, seed):
    opening = tokenizer.encode("Idea: ", add_special_tokens=False)
    ids = torch.tensor([chat(tokenizer, thought_prompt(case)) + opening], device="cuda")
    torch.manual_seed(seed)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=64,
                                do_sample=True, temperature=0.7, top_k=0, top_p=1.0,
                                pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(output[0, ids.shape[-1]:], skip_special_tokens=True).strip().split("\n", 1)[0].strip()


def tactic_like(thought):
    return bool(re.search(r"```", thought) or re.match(
        r"(exact|have|rw|simp|intro|apply|refine|use|constructor|rintro|obtain)\b", thought))


def tactic_prompt(tokenizer, prompt, thought):
    if thought:
        prompt += "\n\nPossible next-step reasoning: " + thought
    return chat(tokenizer, prompt)


class PlannedOpening(Rollouts):
    def compare(self, model, case, choices, seed):
        results = {}
        for arm, ids in choices.items():
            self.opening = ids
            results[arm] = self.group(model, case, seed)
        return results

    def batch(self, model, prompts, maximum, seed):
        if self.opening is not None:
            prompts = [self.opening] * len(prompts)
            self.opening = None
        yield from super().batch(model, prompts, maximum, seed)


def target_score(model, prompt_ids, reference_ids):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        value = float(token_logprobs(model, dict(prompt_ids=prompt_ids, action_ids=reference_ids)).sum())
    if not math.isfinite(value):
        raise RuntimeError("Non-finite hidden tactic score")
    return value


def summarize(rows):
    paired = [row for row in rows if "arms" in row]
    # Detect a literal answer in the thought. This is a diagnostic of answer
    # spelling, and does not claim to detect every equivalent Lean expression.
    clean = [row for row in paired if not row["reference_spelled_out"] and row["thoughts"]["generated"] and not row["tactic_like"]]
    summary = dict(selected=len(rows), paired=len(paired), literal_copies=sum(r["reference_spelled_out"] for r in paired),
                   tactic_like=sum(r["tactic_like"] for r in paired))
    for label, group in (("all", paired), ("nonempty_without_literal_answer", clean)):
        summary[label] = {}
        for arm in ARMS:
            results = [row["arms"][arm] for row in group]
            rewards = [r["reward"] for r in results]
            summary[label][arm] = dict(
                states=len(results), mean_reward=statistics.mean(rewards) if rewards else None,
                median_reward=statistics.median(rewards) if rewards else None,
                positive_reward=sum(x > 0 for x in rewards),
                next_move_accepted=sum(r["next_move_accepted"] for r in results),
                attempts=len(results)*TRIES,
                proof_pass1=sum(r["attempts"][0]["solved"] for r in results),
                proof_pass4=sum(any(a["solved"] for a in r["attempts"]) for r in results))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("project", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    base = args.project / "full-train/student/final"
    frozen = json.loads((args.project / "abhinav/exp4/curriculum-2397/inputs.json").read_text())
    if digest(base / "model.safetensors") != frozen["student_weights_sha256"]:
        raise RuntimeError("Unexpected SFT checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    cases = []
    for case in verified_cases(args.project, "sft_train.jsonl", N*2):
        prompt = re.sub(r"actions remaining: \d+", f"actions remaining: {HORIZON}", case["prompt"])
        if len(chat(tokenizer, prompt)) < 1856 and len(chat(tokenizer, thought_prompt(case))) < 1856:
            cases.append(dict(case, prompt=prompt, horizon=HORIZON))
        if len(cases) == N:
            break
    if len({case["problem_id"] for case in cases}) != N:
        raise RuntimeError("Expected 64 distinct TRAIN states")
    args.output.mkdir()
    receipt = dict(checkpoint=str(base), checkpoint_sha256=frozen["student_weights_sha256"],
                   source="full-train/data/sft_train.jsonl", seed=SEED, attempts=TRIES, horizon=HORIZON,
                   cases=cases)
    (args.output / "inputs.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    model, params = load_student(base, None)
    model.requires_grad_(False)
    del params
    thoughts = []
    with (args.output / "thoughts.jsonl").open("x") as stream:
        for i, case in enumerate(cases):
            thought = sample_thought(model, tokenizer, case, SEED+i)
            thoughts.append(thought)
            stream.write(json.dumps(dict(problem_id=case["problem_id"], prompt=thought_prompt(case),
                                         thought=thought, tactic_like=tactic_like(thought)), ensure_ascii=False) + "\n")
            stream.flush()
            if (i+1) % 8 == 0:
                print(json.dumps(dict(event="thoughts", processed=i+1)), flush=True)
    ranked = sorted(range(N), key=lambda i: (not thoughts[i], len(tokenizer.encode(thoughts[i])), i))
    donors = {}
    for a, b in zip(ranked[::2], ranked[1::2]):
        donors[a], donors[b] = b, a
    rows = []
    runner = PlannedOpening(args.project, args.output, tokenizer)
    try:
        with (args.output / "attempts.jsonl").open("x") as stream:
            for i, case in enumerate(cases):
                if i and i % 8 == 0:
                    runner.reset()
                chosen = dict(no_thought="", generated=thoughts[i], shuffled=thoughts[donors[i]])
                target = tokenizer.encode(case["action"], add_special_tokens=False)
                prompts = {arm: tactic_prompt(tokenizer, case["prompt"], value) for arm, value in chosen.items()}
                if not target or max(len(ids) for ids in prompts.values()) > 2048:
                    raise RuntimeError("Training row exceeds diagnostic prompt limit")
                literal = re.sub(r"\s+", "", case["action"]) in re.sub(r"\s+", "", thoughts[i])
                row = dict(problem_id=case["problem_id"], thought_donor=cases[donors[i]]["problem_id"],
                           thoughts=chosen, reference_spelled_out=literal, tactic_like=tactic_like(thoughts[i]), target_token_count=len(target))
                scores = {arm: target_score(model, value, target) for arm, value in prompts.items()}
                try:
                    outcomes = runner.compare(model, case, prompts, SEED + i*32)
                except (TimeoutError, EOFError) as error:
                    runner.reset()
                    row["censored"] = type(error).__name__
                else:
                    row["arms"] = {}
                    for arm, attempts in outcomes.items():
                        valid = sum(a["actions"][0]["record"]["lean_result"] in {"changed","accepted"}
                                    for a in attempts if a["actions"])
                        for attempt in attempts:
                            for action in attempt["actions"]:
                                action.pop("prompt_ids")
                                action.pop("action_ids")
                        row["arms"][arm] = dict(score=scores[arm], reward=scores[arm]-scores["no_thought"],
                                                next_move_accepted=valid, attempts=attempts)
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if (i+1) % 8 == 0:
                    print(json.dumps(dict(event="paired_rollouts", processed=i+1, **summarize(rows))), flush=True)
    finally:
        runner.resources.close()
    summary = summarize(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(dict(event="complete", **summary)), flush=True)


if __name__ == "__main__":
    main()
