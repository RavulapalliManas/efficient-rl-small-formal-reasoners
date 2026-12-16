#!/usr/bin/env python3
"""Build next-move examples from the eligible TRAIN problems, with restart support."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

HORIZON = 16
FENCE = chr(96) * 3
NAME = re.compile(r"^(?:theorem|lemma)\s+([A-Za-z_][\w']*)\s+(.*?)\s*:=\s*by\b\s?(.*)$", re.S)
DENY = re.compile(r"\b(sorry|admit|axiom|unsafe|native_decide|set_option|run_tac|run_cmd|elab|macro)\b|#")
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "lean", "repl", "mathlib", "model", "splits", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="Bound a separate trial run")
    args = ap.parse_args()
    if not 1 <= args.workers <= 8 or (args.limit is not None and args.limit < 2):
        ap.error("use 1–8 workers and a limit of at least 2")
    sys.path[:0] = [str(args.repo / "scripts" / s) for s in ("train", "eval", "audit", "data")]
    from bench_lean_verifier import Repl, axiom_report, one_command_check, repl_output
    from rl_components.actions import lex_lines, parse_action
    from rl_components.environment import anonymous_header, close_repl, forbidden, state_key
    from rl_components.observations import render_observation
    from rl_components.proofs import tactic_block
    from rl_components.sft import chat_token_lengths
    from transformers import AutoTokenizer
    from verify_external_proofs import HEADER

    frozen = json.loads((args.splits / "manifest.json").read_text())
    for name, expected in frozen["artifact_sha256"].items():
        if sha(args.splits / name) != expected:
            raise RuntimeError(f"Frozen split file changed: {name}")
    excluded = set(json.loads((args.splits / "excluded_ids.json").read_text())["problem_ids"])
    membership = {}
    for line in (args.splits / "families.jsonl").read_text().splitlines():
        group = json.loads(line)["problem_ids"]
        for pid in group:
            if pid in membership:
                raise RuntimeError(f"Repeated split membership: {pid}")
            membership[pid] = min(group)

    source = args.repo / "data/exp031_splits_v4/train.jsonl.gz"
    if sha(source) != frozen["inputs"]["train"]["sha256"]:
        raise RuntimeError("TRAIN does not match the frozen split")
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        all_rows = [json.loads(line) for line in stream]
    if len(all_rows) != len(membership) or {r["id"] for r in all_rows} != membership.keys():
        raise RuntimeError("Frozen split membership differs from TRAIN")
    rows = [r for r in all_rows if r["id"] not in excluded]
    if len(rows) != frozen["counts"]["remaining_train_problems"]:
        raise RuntimeError("Eligible TRAIN count differs from frozen manifest")
    if args.limit is not None:
        rows = sorted(rows, key=lambda r: hashlib.sha256(f"trial:{r['id']}".encode()).digest())[:args.limit]

    args.output.mkdir(parents=True, exist_ok=True)
    prelude = HEADER + "set_option autoImplicit false\n"
    resume = {
        "repo": subprocess.check_output(["git", "-C", args.repo, "rev-parse", "HEAD"], text=True).strip(),
        "mathlib": subprocess.check_output(["git", "-C", args.mathlib, "rev-parse", "HEAD"], text=True).strip(),
        "extractor_sha256": sha(Path(__file__)),
        "source_sha256": sha(source),
        "excluded_sha256": sha(args.splits / "excluded_ids.json"),
        "tokenizer_sha256": sha(args.model / "tokenizer.json"),
        "lean_sha256": sha(args.lean), "repl_sha256": sha(args.repl),
        "eligible_count": len(rows), "limit": args.limit,
    }
    if resume["repo"] != "8ee3c1c89fa244a8c3e460925aee2b1a22d6018a" or \
       resume["mathlib"] != "29dcec074de168ac2bf835a77ef68bbe069194c5":
        raise RuntimeError("Incorrect repository or mathlib revision")
    db = sqlite3.connect(args.output / "traces.sqlite3")
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, payload TEXT)")
    recorded = db.execute("SELECT value FROM meta WHERE key='inputs'").fetchone()
    if recorded and json.loads(recorded[0]) != resume:
        raise SystemExit("Inputs changed; choose a new output folder")
    if not recorded:
        db.execute("INSERT INTO meta VALUES ('inputs', ?)", (json.dumps(resume),))
        db.commit()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    paths = [args.mathlib / ".lake/build/lib", args.mathlib / ".lake/build/lib/lean"]
    for pattern in (".lake/packages/*/.lake/build/lib", ".lake/packages/*/.lake/build/lib/lean"):
        paths.extend(sorted(args.mathlib.glob(pattern)))
    ctx = SimpleNamespace(repl=args.repl, repl_env=dict(
        os.environ, LEAN_PATH=os.pathsep.join(str(p) for p in paths if p.is_dir()),
        PATH=str(args.lean.parent) + os.pathsep + os.environ["PATH"], LEAN_SYSROOT=str(args.lean.parent.parent)))
    local = threading.local()
    processes = []
    registration = threading.Lock()

    def open_repl():
        repl = Repl(ctx, args.output / "lean.log")
        with registration:
            processes.append(repl)
        try:
            response, _, _ = repl.send({"cmd": prelude}, 120)
            error, detail = repl_output(response)
            if error:
                raise RuntimeError("Lean setup failed: " + detail)
            return repl, response["env"]
        except BaseException:
            close_repl(repl)
            raise

    def verify(repl, env_id, header, name, body):
        declaration = "nonrec " + header + " := by\n" + body.rstrip() + "\n"
        cmd = one_command_check(declaration) + declaration + f"#print axioms {name}\n"
        response, _, _ = repl.send({"cmd": cmd, "env": env_id}, 30)
        error, detail = repl_output(response)
        used = axiom_report(response, cmd.count("\n"), name)
        if error or response.get("sorries") or used is None or not set(used) <= ALLOWED:
            return None, detail[:300] or "missing or disallowed axiom report"
        return used, None

    control, env_id = open_repl()
    try:
        for move, valid in (("exact True.intro", True), ("exact False.elim", False)):
            _, error = verify(control, env_id, "theorem trace_control : True", "trace_control", "  " + move)
            if (error is None) != valid:
                raise RuntimeError(f"Proof check control failed: {move}, {error}")
    finally:
        close_repl(control)

    def new_worker():
        local.live, local.live_env = open_repl()
        local.check, local.check_env = open_repl()
        local.uses = 0

    def refresh():
        for name in ("live", "check"):
            repl = getattr(local, name, None)
            if repl is not None and repl.proc.poll() is None:
                close_repl(repl)
        new_worker()

    def trace(row, ref):
        _, clean = lex_lines(ref["proof"].strip().splitlines())
        match = NAME.fullmatch(clean.strip())
        if not match or DENY.search(clean):
            return None, "proof_syntax_or_restricted"
        original_name, statement, body = match.groups()
        if "".join(statement.split()) != "".join(row["statement"].split()):
            return None, "statement_mismatch"
        if re.search(r"(?<![\w'])" + re.escape(original_name) + r"(?![\w'])", body):
            return None, "reference_uses_own_name"
        parsed = parse_action(FENCE + "lean\n" + body + "\n" + FENCE, HORIZON)
        actions = parsed.get("tactics")
        if not actions or any(forbidden(a) or DENY.search(a) for a in actions):
            return None, "unsupported_action_blocks"
        name = "train_" + re.sub(r"[^A-Za-z0-9_]", "_", row["id"])
        header = f"theorem {name} {statement}"
        universes, anonymous = anonymous_header(header)
        response, _, _ = local.live.send({"cmd": universes + anonymous + " := by\n  sorry",
                                          "env": local.live_env}, 30)
        code, detail = repl_output(response)
        if code or len(response.get("sorries", [])) != 1:
            return None, "root_rejected: " + detail[:220]
        root = response["sorries"][0]
        state = root["proofState"]
        goals = root.get("goals", [root["goal"]])
        seen, shown, rendered, steps = {state_key(goals)}, [], [], []
        for i, action in enumerate(actions):
            target = FENCE + "lean\n" + action + "\n" + FENCE
            if parse_action(target, 1).get("tactics") != [action]:
                return None, "action_round_trip_failed"
            for omit in range(len(shown) + 1):
                prompt = render_observation({"kind": "whole", "header": header, "given": ""},
                                            shown, goals, "", [], HORIZON - i, 1, omit=omit)
                messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}]
                total, completion = chat_token_lengths(messages, tokenizer)
                if total < 2048 or completion > 256:
                    break
            usable = total < 2048 and completion <= 256
            wrapped = tactic_block(action)
            response, _, _ = local.live.send({"tactic": wrapped, "proofState": state}, 30)
            code, detail = repl_output(response)
            if code or response.get("sorries") or "goals" not in response:
                return None, "action_rejected: " + detail[:220]
            next_goals = response["goals"]
            key = state_key(next_goals)
            if next_goals and key in seen:
                return None, "repeated_state"
            if not next_goals and i != len(actions) - 1:
                return None, "proof_has_trailing_actions"
            steps.append({"format": "v21_observation", "messages": messages if usable else None,
                          "action": action, "problem_id": row["id"],
                          "proof_id": ref["id"], "step": i + 1, "source_split": "TRAIN",
                          "input_tokens": total, "answer_tokens": completion, "usable_for_training": usable,
                          "before": goals, "after": next_goals})
            seen.add(key)
            state, goals = response["proofState"], next_goals
            shown.append(action)
            rendered.extend("  " + line for line in wrapped.splitlines())
        if goals:
            return None, "goals_still_open"
        proof = "\n".join(rendered)
        used, error = verify(local.check, local.check_env, header, name, proof)
        if error:
            return None, "independent_check: " + error
        return {"proof_id": ref["id"], "proved_with": proof, "axioms": used, "steps": steps}, None

    def process(row):
        if not hasattr(local, "uses") or local.uses >= 100:
            refresh()
        local.uses += 1
        source_name = min(row["sources"])
        reasons = []
        for ref in row["proofs"]:
            try:
                verified, reason = trace(row, ref)
            except (TimeoutError, EOFError):
                refresh()
                reasons.append("lean_timeout_or_closed")
                continue
            except ValueError as exc:
                reasons.append("unsupported_input: " + str(exc)[:180])
                continue
            if verified:
                return row["id"], {"status": "verified", "source": source_name, **verified}
            reasons.append(reason)
        return row["id"], {"status": "rejected", "source": source_name, "reasons": reasons}

    known = {r[0] for r in db.execute("SELECT id FROM results")}
    pending = [r for r in rows if r["id"] not in known]
    counts = Counter(json.loads(v)["status"] for (v,) in db.execute("SELECT payload FROM results"))
    start = time.monotonic()
    print(json.dumps({"eligible": len(rows), "already_processed": len(known), "workers": args.workers}), flush=True)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i in range(0, len(pending), 128):
                tasks = [pool.submit(process, row) for row in pending[i:i+128]]
                for future in as_completed(tasks):
                    pid, outcome = future.result()
                    db.execute("INSERT INTO results VALUES (?, ?)", (pid, json.dumps(outcome, ensure_ascii=False)))
                    counts[outcome["status"]] += 1
                    if sum(counts.values()) % 32 == 0 or sum(counts.values()) == len(rows):
                        db.commit()
                        print(json.dumps({"processed": sum(counts.values()), **counts,
                                          "seconds_this_run": round(time.monotonic() - start, 1)}), flush=True)
    finally:
        for repl in processes:
            if repl.proc.poll() is None:
                close_repl(repl)

    by_source = {}
    tally, exclusions = Counter(), Counter()
    fit, monitor = args.output / "sft_train.jsonl", args.output / "sft_val.jsonl"
    verified_families = set()
    for pid, raw in db.execute("SELECT id, payload FROM results"):
        item = json.loads(raw)
        if item["status"] == "verified" and any(step["usable_for_training"] for step in item["steps"]):
            verified_families.add(membership[pid])
    ordered = sorted(verified_families, key=lambda k: hashlib.sha256(f"monitor:{k}".encode()).digest())
    if len(ordered) < 2:
        raise SystemExit("Need at least two verified families before creating training rows")
    monitor_families = set(ordered[:max(1, len(ordered) // 100)])
    temp_fit, temp_monitor = fit.with_suffix(".tmp"), monitor.with_suffix(".tmp")
    with temp_fit.open("w") as fit_file, temp_monitor.open("w") as monitor_file:
        for pid, raw in db.execute("SELECT id, payload FROM results ORDER BY id"):
            item = json.loads(raw)
            stats = by_source.setdefault(item["source"], Counter())
            stats[item["status"]] += 1
            if item["status"] != "verified":
                exclusions.update(reason.split(": ", 1)[0] for reason in item["reasons"])
                continue
            usable_steps = [step for step in item["steps"] if step["usable_for_training"]]
            tally["rows_excluded_for_length"] += len(item["steps"]) - len(usable_steps)
            if not usable_steps:
                tally["verified_proofs_without_fit_sized_rows"] += 1
                continue
            use_monitor = membership[pid] in monitor_families
            f, key = (monitor_file, "monitor") if use_monitor else (fit_file, "train")
            tally[key + "_proofs"] += 1
            for row in usable_steps:
                f.write(json.dumps({k: row[k] for k in ("format", "messages", "problem_id", "proof_id",
                                                        "step", "input_tokens", "answer_tokens")},
                                   ensure_ascii=False) + "\n")
                tally[key + "_rows"] += 1
                tally[key + "_tokens"] += row["input_tokens"]
    temp_fit.replace(fit)
    temp_monitor.replace(monitor)
    manifest = {"inputs": resume, "results": dict(counts), "by_source": by_source,
                "proof_checks": "live tactic replay and final proof checked in a separate process",
                "example_counts": dict(tally), "reference_failures": dict(exclusions),
                "training_files": {f.name: sha(f) for f in (fit, monitor)}}
    tmp = args.output / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(args.output / "manifest.json")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
