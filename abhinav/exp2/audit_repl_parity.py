#!/usr/bin/env python3
"""Compare cold traces against live Lean REPL steps using repository action and prompt code.

This does not load the private production checker. Terminal proof acceptance
comes from the cold replay separately recorded by the trace builder.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "repl", "lean", "mathlib", "traces", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--extra-traces", type=Path, action="append", default=[])
    parser.add_argument("--model", type=Path, help="Export SFT rows using the tokenizer at this path")
    parser.add_argument("--split-dir", type=Path, help="Frozen split files, required when exporting SFT rows")
    args = parser.parse_args()
    if args.limit < 0 or bool(args.model) != bool(args.split_dir):
        parser.error("use a nonnegative limit and supply --model and --split-dir together")
    sys.path[:0] = [str(args.repo / "scripts" / s) for s in ("train", "eval", "audit", "data")]
    from bench_lean_verifier import Repl, repl_output
    from rl_components.actions import parse_action
    from rl_components.environment import anonymous_header, close_repl, forbidden, state_key
    from rl_components.observations import render_observation
    from rl_components.proofs import tactic_block
    from verify_external_proofs import HEADER

    args.output.mkdir(parents=True, exist_ok=False)
    roots = [args.mathlib / ".lake/build/lib", args.mathlib / ".lake/build/lib/lean"]
    for pattern in (".lake/packages/*/.lake/build/lib", ".lake/packages/*/.lake/build/lib/lean"):
        roots.extend(sorted(args.mathlib.glob(pattern)))
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(str(p) for p in roots if p.is_dir()),
               PATH=str(args.lean.parent) + os.pathsep + os.environ["PATH"],
               LEAN_SYSROOT=str(args.lean.parent.parent))
    ctx = SimpleNamespace(repl=args.repl, repl_env=env)
    input_paths = [args.traces, *args.extra_traces]
    traces = [json.loads(line) for path in input_paths for line in path.read_text().splitlines()]
    eligible = {}
    if args.model:
        from transformers import AutoTokenizer
        from rl_components.sft import chat_token_lengths

        frozen = json.loads((args.split_dir / "manifest.json").read_text())
        for name, expected in frozen["artifact_sha256"].items():
            if hashlib.sha256((args.split_dir / name).read_bytes()).hexdigest() != expected:
                raise SystemExit(f"Frozen split file changed: {name}")
        excluded = set(json.loads((args.split_dir / "excluded_ids.json").read_text())["problem_ids"])
        for line in (args.split_dir / "families.jsonl").read_text().splitlines():
            family = json.loads(line)["problem_ids"]
            for problem in set(family) - excluded:
                eligible[problem] = min(family)
        ids = [item["problem_id"] for item in traces]
        if len(set(ids)) != len(ids):
            raise SystemExit("Duplicate problem in trace inputs")
        if any(item["problem_id"] not in eligible or item["source_split"] != "TRAIN"
               or not item["full_replay_accepted"] for item in traces):
            raise SystemExit("Only cold-verified traces from eligible TRAIN problems may be exported")
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    nested = [item for item in traces if any("\n" in step["action"] for step in item["steps"])]
    flat = [item for item in traces if item not in nested]
    selected = nested[:args.limit // 2] + flat[:args.limit // 2]
    remaining = [item for item in nested + flat if item not in selected]
    selected += remaining[:args.limit - len(selected)]
    if not args.limit:
        selected = traces
    totals = Counter()
    training_pool = []
    normalize = lambda text: " ".join(text.split())

    with (args.output / "details.jsonl").open("w", encoding="utf-8") as out:
        for item in selected:
            problem_id = item.get("problem_id", item.get("id"))
            detail = {"problem_id": problem_id, "source": item.get("source"),
                      "nested": item in nested, "steps": [], "status": "match"}
            repl = Repl(ctx, args.output / "lean-errors.log")
            totals["theorems_probed"] += 1
            try:
                response, _, _ = repl.send({"cmd": HEADER + "set_option autoImplicit false\n"}, 120)
                code, error = repl_output(response)
                if code:
                    raise RuntimeError(error)
                universes, header = anonymous_header(item["header"])
                response, _, _ = repl.send({
                    "cmd": universes + header + " := by\n  sorry",
                    "env": response["env"],
                }, 30)
                code, error = repl_output(response)
                if code or len(response.get("sorries", [])) != 1:
                    raise RuntimeError(error or "missing unique root goal")
                root = response["sorries"][0]
                state, goals = root["proofState"], root.get("goals", [root["goal"]])
                seen = {state_key(goals)}
                shown = []
                live_rows = []
                for i, step in enumerate(item["steps"]):
                    before = "\n\n".join(goals)
                    record = {"index": i + 1, "action": step["action"],
                              "before_match": normalize(before) == normalize(step["before"])}
                    detail["steps"].append(record)
                    target = step["messages"][1]["content"]
                    prompt = step["messages"][0]["content"]
                    parse = parse_action(target, 1)
                    if parse.get("tactics") != [step["action"]] or forbidden(target):
                        raise RuntimeError("action rejected by the repository policy parser")
                    expected = render_observation({"kind": "whole", "header": item["header"], "given": ""},
                                                  shown, goals, "", [], item.get("horizon", 8) - i, 1)
                    record["prompt_match"] = prompt == expected
                    response, _, _ = repl.send({
                        "tactic": tactic_block(step["action"]),
                        "proofState": state,
                    }, 30)
                    code, error = repl_output(response)
                    if code or response.get("sorries") or "goals" not in response:
                        raise RuntimeError(error or "REPL returned no proof state")
                    state, goals = response["proofState"], response["goals"]
                    after = "\n\n".join(goals) if goals else "no goals"
                    key = state_key(goals)
                    if goals and key in seen:
                        raise RuntimeError("live environment would reject a repeated state")
                    seen.add(key)
                    record["after_match"] = normalize(after) == normalize(step["after"])
                    record.update(live_before=before, live_after=after, cold_before=step["before"],
                                  cold_after=step["after"])
                    totals["steps_replayed"] += 1
                    totals["exact_prompt_matches"] += int(record["prompt_match"])
                    if not record["before_match"] or not record["after_match"]:
                        detail["status"] = "state_mismatch"
                        totals["steps_with_state_mismatch"] += 1
                    if args.model:
                        live_rows.append({
                            "format": "v21_observation",
                            "problem_id": problem_id,
                            "proof_id": item["proof_id"],
                            "step": i + 1,
                            "source_split": "TRAIN",
                            "state_source": "live Lean REPL",
                            "messages": [{"role": "user", "content": expected},
                                         {"role": "assistant", "content": target}],
                        })
                    shown.append(step["action"])
                if goals:
                    raise RuntimeError("proof ended with goals remaining")
                totals["closed_in_live_repl"] += 1
                totals["closed_nested_in_live_repl"] += int(detail["nested"])
                if args.model:
                    lengths = [chat_token_lengths(row["messages"], tokenizer) for row in live_rows]
                    if all(full < 2048 and action <= 256 for full, action in lengths):
                        training_pool.append((eligible[problem_id], live_rows))
                        totals["exported_proofs"] += 1
                        totals["longest_row_tokens"] = max(
                            totals["longest_row_tokens"], max(full for full, _ in lengths))
                    else:
                        totals["proofs_excluded_for_token_budget"] += 1
                        detail["export_excluded"] = "token budget"
            except (TimeoutError, EOFError, RuntimeError, ValueError, KeyError) as exc:
                detail.update(status="replay_error", error=f"{type(exc).__name__}: {exc}"[:800])
            finally:
                close_repl(repl)
            totals[detail["status"]] += 1
            out.write(json.dumps(detail, ensure_ascii=False) + "\n")
            print(json.dumps({"problem_id": problem_id, "status": detail["status"],
                              "error": detail.get("error")}), flush=True)
    if args.model:
        families = sorted({family for family, _ in training_pool},
                          key=lambda family: hashlib.sha256(f"20261201:{family}".encode()).hexdigest())
        if len(families) < 2:
            raise SystemExit("Need at least two verified families for fitting and loss monitoring")
        monitor = set(families[:max(1, len(families) // 6)])
        with (args.output / "sft_train.jsonl").open("x") as fit, \
             (args.output / "sft_val.jsonl").open("x") as val:
            for family, example_rows in training_pool:
                out = val if family in monitor else fit
                label = "monitor" if family in monitor else "fit"
                totals[f"{label}_proofs"] += 1
                totals[f"{label}_rows"] += len(example_rows)
                for row in example_rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        totals["monitor_families"] = len(monitor)
        totals["fit_families"] = len(families) - len(monitor)
    summary = {"trace_sha256": {p.name + f":{i}": hashlib.sha256(p.read_bytes()).hexdigest()
                               for i, p in enumerate(input_paths)},
               "checks": dict(totals), "production_checker_loaded": False,
               "nested_selected": sum(any("\n" in step["action"] for step in item["steps"]) for item in selected)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
