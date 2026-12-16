#!/usr/bin/env python3
"""Build a cold-replay Lean TRAIN audit set with pre-action goal-state evidence."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import random
import resource
import textwrap
import subprocess
import sys
import tempfile
import time

PRELUDE = ("import Mathlib\nimport Aesop\nopen BigOperators Real Nat Topology Rat\n"
           "set_option autoImplicit false\nset_option maxHeartbeats 400000\n")
FORBIDDEN = re.compile(r"#|/-|--|\b(sorry|admit|axiom|unsafe|native_decide|set_option|run_tac|run_cmd|elab|macro)\b")
THEOREM = re.compile(r"theorem\s+([A-Za-z_][A-Za-z_0-9']*)\s+(.*?)\s*:=\s*by[ \t]*\n(.*)\Z", re.S)
TACTIC = re.compile(r"(intros?|rintro|have|let|obtain|rcases|refine|exact|apply|rw|simp|simp_all|simpa|omega|norm_num|linarith|nlinarith|induction|cases|cases'|first|suffices|by_cases|push_neg|ring|ring_nf|field_simp|assumption|rfl|use|positivity|aesop|tauto|constructor|ext)\b")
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


def action_blocks(body):
    """Split at proof-body indentation, retaining bullet branches as intact units."""
    lines = body.splitlines()
    if not lines:
        return None
    indent = min((len(x) - len(x.lstrip(" ")) for x in lines if x.strip()), default=99)
    if indent < 2 or indent > 8:
        return None
    blocks, current = [], []
    for line in lines:
        if not line.strip():
            if current:
                current.append(line)
            continue
        width = len(line) - len(line.lstrip(" "))
        if width < indent:
            return None
        if width == indent and current and not line.lstrip().startswith(("|", "<;>", "else ", "with ")):
            blocks.append(current)
            current = []
        current.append(line)
    if current:
        blocks.append(current)
    # Require every block to begin with a recognized tactic or a bullet. Deeper
    # lines are deliberately kept inside that action so nested syntax survives.
    for block in blocks:
        first = next((x.strip() for x in block if x.strip()), "")
        if not (first.startswith("·") or first.startswith("case ") or TACTIC.match(first)):
            return None
    return blocks


def trace(row, reference, args, env, render, parse, lex):
    original = reference["proof"].strip()
    proof = original
    if args.strip_line_comments and "/-" not in original:
        # Use the repository lexer so -- inside a string is preserved.
        _, proof = lex(original.splitlines())
        proof = proof.rstrip()
    match = THEOREM.fullmatch(proof)
    if not match or len(proof) > 6000 or FORBIDDEN.search(proof):
        return None, "outside_smoke_subset"
    name, statement, body = match.groups()
    if "".join(statement.split()) != "".join(row["statement"].split()):
        return None, "statement_mismatch"
    blocks = action_blocks(body)
    if not blocks or len(blocks) > 16 or any(sum(map(len, b)) > 1200 for b in blocks):
        return None, "outside_block_tactic_subset"
    axiom_command = f"#print axioms {name}"
    messages, error = replay(args.lean, env, PRELUDE + original + "\n" + axiom_command + "\n", args.timeout)
    if error:
        return None, "full_replay: " + error
    used = axioms(messages)
    if used is None or set(used) - ALLOWED_AXIOMS:
        return None, "axiom_check_failed"

    header = f"theorem {name} {statement}"
    code = (PRELUDE + header + " := by\n").splitlines()
    positions = []
    actions = []
    for block in blocks:
        first = next(x for x in block if x.strip())
        indent = len(first) - len(first.lstrip(" "))
        code.append(" " * indent + "trace_state")
        positions.append(len(code))
        code.extend(block)
        actions.append(textwrap.dedent("\n".join(block)).rstrip())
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
    for i, (action, position) in enumerate(zip(actions, positions)):
        before = states[position]
        after = states[positions[i + 1]] if i + 1 < len(positions) else "no goals"
        if before == after:
            return None, "unchanged_state"
        prompt = render(task, prefix, [before], "", [], 16 - i, 1)
        target = f"{fence}lean\n{action}\n{fence}"
        parsed = parse(target, 1).get("tactics")
        if parsed != [action] or len(prompt) > 6400:
            return None, "action_format_or_prompt_length"
        steps.append(dict(index=i + 1, before=before, action=action, after=after, prefix=list(prefix),
                          messages=[dict(role="user", content=prompt), dict(role="assistant", content=target)]))
        prefix.append(action)
    return dict(problem_id=row["id"], proof_id=reference["id"], source_split="TRAIN",
                audit_only=True, horizon=16, source_evidence="cold_original_strict_lean_replay",
                header=header, reference_proof=original, allowed_axioms=used,
                full_replay_accepted=True, steps=steps), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "lean", "mathlib", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--excluded-ids", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--panel-from", type=Path, help="Reuse problem IDs and source labels from an earlier panel")
    parser.add_argument("--source", help="Restrict an earlier panel to one source")
    parser.add_argument("--strip-line-comments", action="store_true")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--timeout", type=int, default=35)
    args = parser.parse_args()
    if args.limit < 1 or (args.source and not args.panel_from):
        parser.error("positive --limit required; --source requires --panel-from")
    sys.path.insert(0, str(args.repo / "scripts/train"))
    from rl_components.actions import lex_lines, parse_action
    from rl_components.observations import render_observation

    paths = [args.mathlib / ".lake/build/lib", args.mathlib / ".lake/build/lib/lean"]
    for pattern in (".lake/packages/*/.lake/build/lib", ".lake/packages/*/.lake/build/lib/lean"):
        paths.extend(sorted(args.mathlib.glob(pattern)))
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(str(p) for p in paths if p.is_dir()))
    inputs = args.repo / "data/exp031_splits_v4"
    source = inputs / "train.jsonl.gz"
    protected = {r["id"] for name in ("dev.jsonl", "test_pool.jsonl") for r in rows(inputs / name)}
    excluded_value = json.loads(args.excluded_ids.read_text(encoding="utf-8"))
    excluded = set(excluded_value if isinstance(excluded_value, list) else excluded_value["problem_ids"])
    counts, traces, diagnostics = Counter(), [], []
    started = time.monotonic()
    buckets = {}
    for row in rows(source):
        if row["id"] in protected and row["id"] not in excluded:
            raise SystemExit(f"unquarantined TRAIN/DEV or TEST ID overlap: {row['id']}")
        if row["id"] in excluded:
            continue
        # Attribute to the first available source deterministically.
        names = sorted(row.get("sources") or {p["source"] for p in row["proofs"]})
        source_name = names[0] if names else "unspecified"
        buckets.setdefault(source_name, []).append(row)
    rng = random.Random(args.seed)
    for name in sorted(buckets):
        rng.shuffle(buckets[name])
    panel = []
    while len(panel) < args.limit and any(buckets.values()):
        for name in sorted(buckets):
            if buckets[name] and len(panel) < args.limit:
                panel.append((name, buckets[name].pop()))
    if args.panel_from:
        lookup = {row["id"]: (name, row) for name, bucket in buckets.items() for row in bucket}
        lookup.update({row["id"]: (name, row) for name, row in panel})
        requested = [r for r in json.loads(args.panel_from.read_text()) if not args.source or r["source"] == args.source]
        if not requested or len(requested) > args.limit:
            raise SystemExit("reused panel is empty or exceeds limit")
        panel = [lookup[r["problem_id"]] for r in requested]
        if any(name != record["source"] for (name, _), record in zip(panel, requested)):
            raise SystemExit("reused panel source labels do not match")
    elif len(panel) != args.limit:
        raise SystemExit(f"only {len(panel)} eligible problems for the trace audit")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "audit_panel.json").write_text(
        json.dumps([{"problem_id": row["id"], "source": name} for name, row in panel], indent=2)+"\n")
    source_counts = {}
    with (args.output / "verified_traces.jsonl").open("w", encoding="utf-8") as trace_file, \
         (args.output / "problem_results.jsonl").open("w", encoding="utf-8") as receipt_file:
        for name, row in panel:
            source_count = source_counts.setdefault(name, Counter())
            source_count["selected"] += 1
            reasons = []
            item = None
            start = time.monotonic()
            for reference in row["proofs"]:
                item, reason = trace(row, reference, args, env, render_observation, parse_action, lex_lines)
                if item:
                    break
                reasons.append(reason)
                counts[reason.split(": ", 1)[0]] += 1
                if len(diagnostics) < 12 and ": " in reason:
                    diagnostics.append(reason)
            audit = {"problem_id": row["id"], "source": name,
                     "seconds": round(time.monotonic() - start, 3)}
            if item:
                item["source"] = name
                traces.append(item)
                nested = sum("\n" in step["action"] for step in item["steps"])
                source_count["verified"] += 1
                source_count["steps"] += len(item["steps"])
                source_count["nested_steps"] += nested
                counts["nested_steps"] += nested
                counts["nested_theorems"] += bool(nested)
                counts["verified_steps"] += len(item["steps"])
                trace_file.write(json.dumps(item, ensure_ascii=False) + "\n")
                audit.update(status="verified", steps=len(item["steps"]), nested_steps=nested)
            else:
                source_count["rejected"] += 1
                audit.update(status="rejected", reasons=reasons)
            receipt_file.write(json.dumps(audit, ensure_ascii=False) + "\n")
            print(json.dumps(audit, ensure_ascii=False), flush=True)
    receipt = {"train_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "excluded_ids_sha256": hashlib.sha256(args.excluded_ids.read_bytes()).hexdigest(),
               "audit_only": True, "live_rl_parity_claimed": False,
               "selection": "reused panel" if args.panel_from else "fixed seeded round robin by source",
               "source_filter": args.source, "strip_line_comments": args.strip_line_comments,
               "seed": args.seed, "selected_problems": len(panel), "by_source": source_counts,
               "verified_theorems": len(traces), "excluded_ids": len(excluded),
               "elapsed_seconds": round(time.monotonic() - started, 2),
               "peak_lean_child_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
               "counts": counts, "representative_rejections": diagnostics}
    (args.output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
