#!/usr/bin/env python3
"""Repeat the Exp 4 continuation audit on its exact saved 48 paired TRAIN states."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer

from continuation_audit import AuditRollouts, record_result
from repeat_diagnostics import TextTokenizer, save
from teacher_audit import digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.project / "abhinav"
    source = root / "exp4/continuation-2404/inputs.json"
    original = json.loads(source.read_text())
    cases = original["cases"]
    if len({case["problem_id"] for case in cases}) != 48:
        raise RuntimeError("Expected 48 original states")
    base = root / "exp3/run-2313/student/final"
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    tok = TextTokenizer(tok)
    model = AutoModelForMultimodalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda:0",
                                                     local_files_only=True).eval()
    model.requires_grad_(False)
    args.output.mkdir()
    save(args.output / "inputs.json", dict(source=str(source), source_sha256=digest(source),
         checkpoint=str(base), weights_sha256=digest(base/"model.safetensors"), settings=original))
    totals = {case["stratum"]: Counter() for case in cases}
    runner = AuditRollouts(args.project, args.output, tok)
    try:
        with (args.output/"attempts.jsonl").open("x") as stream:
            for i, case in enumerate(cases, 1):
                pid = case["problem_id"]
                count = totals[case["stratum"]]
                row = dict(problem_id=pid, stratum=case["stratum"])
                if len(tok.encode(case["generated"], add_special_tokens=False)) > original["action_tokens"]:
                    row["censored"] = "forced_move_token_limit"
                    count["censored"] += 1
                else:
                    try:
                        result = runner.compare(model, case, original["seed"] + i*16)
                    except (TimeoutError, EOFError) as error:
                        runner.reset()
                        count["censored"] += 1
                        row["censored"] = type(error).__name__
                    else:
                        record_result(case, result, count)
                        row["attempts"] = result
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if i % 8 == 0:
                    print(json.dumps(dict(processed=i, counts=totals)), flush=True)
    finally:
        runner.resources.close()
    save(args.output/"summary.json", totals)


if __name__ == "__main__":
    main()
