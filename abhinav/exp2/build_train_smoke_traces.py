#!/usr/bin/env python3
"""Produce verified next-action examples from a small, flat EXP-031 TRAIN subset."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PRELUDE = ("import Mathlib\nimport Aesop\nopen BigOperators Real Nat Topology Rat\n"
           "set_option autoImplicit false\nset_option maxHeartbeats 400000\n")
FORBIDDEN = re.compile(r"#|/-|--|\b(sorry|admit|axiom|unsafe|native_decide|set_option|run_tac|run_cmd|elab|macro)\b")
THEOREM = re.compile(r"theorem\s+([A-Za-z_][A-Za-z_0-9']*)\s+(.*?)\s*:=\s*by[ \t]*\n(.*)\Z", re.S)
TACTIC = re.compile(r"(intros?|rintro|have|let|obtain|rcases|refine|exact|apply|rw|simp|simp_all|simpa|omega|norm_num|linarith|nlinarith|ring|ring_nf|field_simp|assumption|rfl|use|positivity|aesop|tauto|constructor|ext)\b")
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def replay(lean, env, source, timeout):
    with tempfile.TemporaryDirectory(prefix="train_smoke_") as directory:
        file = Path(directory) / "Replay.lean"
        file.write_text(source, encoding="utf-8")
        try:
            result = subprocess.run([str(lean), "--json", "-j1", "-M8192", str(file)], env=env,
                                    capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "timeout"
    messages = []
    for line in result.stdout.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict) and "severity" in message:
            messages.append(message)
    errors = [str(m["data"]) for m in messages if m["severity"] == "error"
              or (m["severity"] == "warning" and "sorry" in str(m["data"]).lower())]
    if result.returncode or errors:
        return None, (errors or [result.stderr or result.stdout or "nonzero exit"])[0][:350]
    return messages, None


def axioms(messages):
    for message in messages:
        data = str(message["data"])
        if "does not depend on any axioms" in data:
            return []
        match = re.search(r"depends on axioms:\s*\[([^\]]*)\]", data)
        if match:
            return sorted(x.strip() for x in match[1].split(",") if x.strip())
    return None


def trace(row, reference, args, env, render, parse):
    proof = reference["proof"].strip()
    match = THEOREM.fullmatch(proof)
    if not match or len(proof) > 1600 or FORBIDDEN.search(proof):
        return None, "outside_smoke_subset"
    name, statement, body = match.groups()
    if "".join(statement.split()) != "".join(row["statement"].split()):
        return None, "statement_mismatch"
    lines = body.splitlines()
    if not 2 <= len(lines) <= 7 or any(
        not line.startswith("  ") or len(line) > 240 or not TACTIC.match(line[2:]) for line in lines
    ):
        return None, "outside_flat_tactic_subset"
    axiom_command = f"#print axioms {name}"
    messages, error = replay(args.lean, env, PRELUDE + proof + "\n" + axiom_command + "\n", args.timeout)
    if error:
        return None, "full_replay: " + error
    used = axioms(messages)
    if used is None or set(used) - ALLOWED_AXIOMS:
        return None, "axiom_check_failed"

    header = f"theorem {name} {statement}"
    code = (PRELUDE + header + " := by\n").splitlines()
    positions = []
    for line in lines:
        code.append("  trace_state")
        positions.append(len(code))
        code.append(line)
    messages, error = replay(args.lean, env, "\n".join(code + [axiom_command]) + "\n", args.timeout)
    if error:
        return None, "trace_replay: " + error
    if axioms(messages) != used:
        return None, "trace_axiom_mismatch"
    states = {m.get("pos", {}).get("line"): str(m["data"]).strip()
              for m in messages if m["severity"] in {"information", "info"}}
    if any(not states.get(p) or "⊢" not in states[p] for p in positions):
        return None, "missing_pre_action_state: " + str(messages[:1])[:350]

    steps, prefix = [], []
    fence = chr(96) * 3
    task = {"kind": "whole", "header": header, "given": ""}
    for i, (line, position) in enumerate(zip(lines, positions)):
        action = line[2:]
        before = states[position]
        after = states[positions[i + 1]] if i + 1 < len(positions) else "no goals"
        if before == after:
            return None, "unchanged_state"
        prompt = render(task, prefix, [before], "", [], 8 - i, 1)
        target = f"{fence}lean\n{action}\n{fence}"
        if parse(target, 1).get("tactics") != [action] or len(prompt) > 3600:
            return None, "action_format_or_prompt_length"
        steps.append(dict(index=i + 1, before=before, action=action, after=after, prefix=list(prefix),
                          messages=[dict(role="user", content=prompt), dict(role="assistant", content=target)]))
        prefix.append(action)
    return dict(problem_id=row["id"], proof_id=reference["id"], source_split="TRAIN",
                smoke_only=True, header=header, reference_proof=proof, allowed_axioms=used,
                full_replay_accepted=True, steps=steps), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "lean", "mathlib", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--scan", type=int, default=1600)
    parser.add_argument("--timeout", type=int, default=35)
    args = parser.parse_args()
    if args.limit < 4:
        parser.error("--limit must be at least 4")
    sys.path.insert(0, str(args.repo / "scripts/train"))
    from rl_components.actions import parse_action
    from rl_components.observations import render_observation

    paths = [args.mathlib / ".lake/build/lib", args.mathlib / ".lake/build/lib/lean"]
    for pattern in (".lake/packages/*/.lake/build/lib", ".lake/packages/*/.lake/build/lib/lean"):
        paths.extend(sorted(args.mathlib.glob(pattern)))
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(str(p) for p in paths if p.is_dir()))
    inputs = args.repo / "data/exp031_splits_v4"
    source = inputs / "train.jsonl.gz"
    protected = {r["id"] for name in ("dev.jsonl", "test_pool.jsonl") for r in rows(inputs / name)}
    counts, traces, diagnostics = Counter(), [], []
    for i, row in enumerate(rows(source)):
        if i >= args.scan or len(traces) >= args.limit:
            break
        if row["id"] in protected:
            raise SystemExit(f"TRAIN/DEV or TEST ID overlap: {row['id']}")
        counts["scanned"] += 1
        for reference in row["proofs"]:
            result, reason = trace(row, reference, args, env, render_observation, parse_action)
            if result:
                traces.append(result)
                print(json.dumps({"trace": result["problem_id"], "steps": len(result["steps"])}), flush=True)
                break
            counts[reason.split(": ", 1)[0]] += 1
            if len(diagnostics) < 12 and ": " in reason:
                diagnostics.append(reason)

    if len(traces) < args.limit:
        raise SystemExit(json.dumps({"verified_so_far": len(traces), "counts": counts, "diagnostics": diagnostics}))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "verified_traces.jsonl").open("w", encoding="utf-8") as trace_file, \
         (args.output / "sft_train.jsonl").open("w", encoding="utf-8") as train_file, \
         (args.output / "sft_val.jsonl").open("w", encoding="utf-8") as val_file:
        for i, item in enumerate(traces):
            split = "loss_monitor" if i >= len(traces) - 2 else "fit"
            item["smoke_split"] = split
            trace_file.write(json.dumps(item, ensure_ascii=False) + "\n")
            output = val_file if split == "loss_monitor" else train_file
            for step in item["steps"]:
                counts[f"{split}_rows"] += 1
                output.write(json.dumps({
                    "format": "v21_observation", "messages": step["messages"],
                    "problem_id": item["problem_id"], "proof_id": item["proof_id"],
                    "step": step["index"], "source_split": "TRAIN", "smoke_only": True,
                }, ensure_ascii=False) + "\n")
    receipt = {"train_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "smoke_only": True, "verified_theorems": len(traces),
               "counts": counts, "representative_rejections": diagnostics}
    (args.output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
