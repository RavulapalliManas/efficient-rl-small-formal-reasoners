#!/usr/bin/env python3
"""Repeat the original 24-state one-move RL smoke with Qwen3.5."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from repeat_diagnostics import TextTokenizer, save
from repeat_rl import load
from rl_curriculum import save_weights
from rl_smoke import ARMS, GROUPS_PER_ROUND, ROUNDS, SEED, TRIES, release_cuda, sample_groups, train
from teacher_audit import Lean, Teacher, digest, teacher_bonus, verified_cases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("project", "output", "export"):
        ap.add_argument("--"+field, type=Path, required=True)
    args = ap.parse_args()
    root = args.project/"abhinav"
    original = root/"exp4/run-2379/inputs.json"
    source = json.loads(original.read_text())
    cases = list(verified_cases(args.project, "sft_train.jsonl", ROUNDS*GROUPS_PER_ROUND))
    keys = ("problem_id", "step", "proof_id")
    if [{k:c[k] for k in keys} for c in cases] != source["cases"]:
        raise RuntimeError("The original 24-state smoke panel changed")
    base = root/"exp3/run-2313/student/final"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    args.output.mkdir()
    save(args.output/"inputs.json", dict(source=str(original), source_sha256=digest(original),
         checkpoint=str(base), weights_sha256=digest(base/"model.safetensors"), settings=source))
    weights, optimizer = {arm: None for arm in ARMS}, {arm: None for arm in ARMS}
    with ExitStack() as resources:
        lean, check = (Lean(args.project,args.output) for _ in ARMS)
        for instance in (lean, check):
            resources.callback(instance.close, instance.repl)
        for i in range(ROUNDS):
            start = i*GROUPS_PER_ROUND
            chunk = cases[start:start+GROUPS_PER_ROUND]
            out = args.output/f"round-{i+1:02d}"
            out.mkdir()
            groups = {}
            for arm in ARMS:
                model, params = load(base, weights[arm])
                groups[arm] = sample_groups(model, TextTokenizer(tok), lean, check, chunk, SEED+start)
                del model, params
                release_cuda()
            changed = [r for group in groups["teacher"] for r in group if r["record"]["lean_result"]=="changed"]
            if changed:
                teacher = Teacher(args.project)
                cached = {}
                for row in changed:
                    key = row["problem_id"], row["record"]["action"]
                    if key not in cached:
                        cached[key] = teacher.judge(row["record"])
                    row["teacher"] = cached[key]
                    row["bonus"] = teacher_bonus(row["record"], cached[key]["judgment"])
                del teacher
                release_cuda()
            with (out/"attempts.jsonl").open("x") as stream:
                metrics = {}
                for arm in ARMS:
                    model, params = load(base, weights[arm])
                    weights[arm], optimizer[arm], stats = train(model, params, groups[arm], arm, optimizer[arm])
                    save_weights(out/f"{arm}.safetensors", weights[arm])
                    del model, params
                    release_cuda()
                    rows = [r for group in groups[arm] for r in group]
                    for row in rows:
                        row.pop("prompt_ids")
                        row.pop("action_ids")
                        stream.write(json.dumps(dict(arm=arm, **row), ensure_ascii=False)+"\n")
                    metrics[arm] = dict(attempts=len(rows), completed=sum(r["terminal"] for r in rows),
                                        outcomes=dict(Counter(r["record"]["lean_result"] for r in rows)), **stats)
            save(out/"metrics.json", metrics)
            print(json.dumps(dict(round=i+1, metrics=metrics)), flush=True)
    for arm in ARMS:
        model = AutoModelForMultimodalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
        model.load_state_dict(weights[arm], strict=False)
        model.save_pretrained(args.export/arm)
        tok.save_pretrained(args.export/arm)


if __name__ == "__main__":
    main()
