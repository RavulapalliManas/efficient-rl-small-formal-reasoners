#!/usr/bin/env python3
"""Evaluate the trained student on the protected TEST panel with live Lean feedback."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace

SEED = 20261201
ATTEMPTS = 4
HORIZON = 16
TOKEN_BUDGET = 512
ACTION_BUDGET = 128
PROMPT_BUDGET = 2048
BLOCK = 24
FENCE = chr(96) * 3


def panel(rows, limit):
    """Allocate by source in proportion to DEV, with stable random draws."""
    buckets = defaultdict(list)
    for row in rows:
        key = sorted(row["sources"])[0]
        buckets[key].append({"problem_id": row["id"], "source": key, "statement": row["statement"]})
    desired = {key: limit * len(values) / len(rows) for key, values in buckets.items()}
    quota = {key: int(value) for key, value in desired.items()}
    for key in sorted(quota, key=lambda k: (-(desired[k] - quota[k]), k))[:limit - sum(quota.values())]:
        quota[key] += 1
    rng = random.Random(SEED)
    selected = []
    for key in sorted(buckets):
        selected.extend(rng.sample(sorted(buckets[key], key=lambda row: row["problem_id"]), quota[key]))
    rng.shuffle(selected)
    return selected


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "repl", "lean", "mathlib", "base", "trained", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--qwen35", action="store_true", help="Use the Exp 3 Qwen3.5 text interface")
    ap.add_argument("--limit", type=int, default=None, help="Run a small separate smoke check")
    ap.add_argument("--repl-workers", type=int, default=1)
    ap.add_argument("--prior-output", type=Path, help="Reuse complete batches from an interrupted evaluation")
    ap.add_argument("--prior-log", type=Path, help="Progress log for --prior-output")
    ap.add_argument("--prior-arms", choices=("base", "both"), default="both",
                    help="Reuse only the base when evaluating a new trained checkpoint")
    ap.add_argument("--setup-retry", type=Path, help="Restore pinned source context for previously unscored TEST problems")
    ap.add_argument("--setup-retry-from", type=Path, help="Original completed TEST output for --setup-retry")
    ap.add_argument("--setup-retry-reference-panel", type=Path,
                    help="Apply the pinned context repairs to another model on the exact same TEST panel")
    args = ap.parse_args()
    if args.setup_retry_reference_panel and not args.setup_retry:
        ap.error("--setup-retry-reference-panel requires --setup-retry")
    if args.setup_retry_from and not args.setup_retry:
        ap.error("--setup-retry-from requires --setup-retry")
    if args.setup_retry and (args.limit is not None or args.prior_output):
        ap.error("--setup-retry cannot be combined with --limit or --prior-output")
    if not 1 <= args.repl_workers <= 3:
        ap.error("use 1 to 3 Lean processes")
    if bool(args.prior_output) != bool(args.prior_log):
        ap.error("--prior-output and --prior-log must be supplied together")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.repo / "scripts" / s) for s in ("train", "eval", "audit", "data")]
    from bench_lean_verifier import Repl, one_command_check, repl_output
    from rl_components.environment import LeanEpisode, anonymous_header, close_repl, forbidden
    from verify_external_proofs import HEADER
    from audit_train_traces import replay, ALLOWED_AXIOMS
    from transformers import AutoModelForCausalLM, AutoTokenizer, StopStringCriteria, StoppingCriteria
    import torch
    if args.qwen35:
        from transformers import AutoModelForMultimodalLM
        from repeat_diagnostics import TextTokenizer
        model_class = AutoModelForMultimodalLM
    else:
        model_class = AutoModelForCausalLM

    data = args.repo / "data"
    files = {name: data / f"exp031_testsets_v2/test_{name}.jsonl" for name in ("general", "number_theory")}
    pool_path = data / "exp031_splits_v4/test_pool.jsonl"
    ratings = {name: [json.loads(line) for line in path.read_text().splitlines()] for name, path in files.items()}
    published = {name: {row["id"] for row in items} for name, items in ratings.items()}
    if {name: len(ids) for name, ids in published.items()} != {"general": 1000, "number_theory": 1557}:
        raise RuntimeError("Published test list counts changed")
    unique = set().union(*published.values())
    if len(unique) != 2316:
        raise RuntimeError("Protected test union count changed")
    pool = {row["id"]: row for row in (json.loads(line) for line in pool_path.read_text().splitlines())}
    chosen = []
    for key in sorted(unique):
        problem = pool[key]
        if not problem["elaborates"] or problem["trivial"] or problem["flagged"]:
            raise RuntimeError(f"Unscreened problem in protected test set: {key}")
        versions = [v for v in problem["versions"] if v["elaborates"] and not v.get("trivial")
                    and not v.get("vacuous") and not v.get("negation_proved")]
        if not versions:
            raise RuntimeError(f"No eligible statement for {key}")
        version = next((v for v in versions if v["rid"] == key), versions[0])
        chosen.append({"problem_id": key, "statement": version["statement"], "statement_id": version["rid"],
                       "sets": [name for name, ids in published.items() if key in ids]})
    random.Random(SEED).shuffle(chosen)
    if args.limit is not None:
        if not 1 <= args.limit <= len(chosen):
            ap.error("limit is outside the test panel size")
        chosen = chosen[:args.limit]
    panel_receipt = {
        "source_sha256": {**{name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
                          "pool": hashlib.sha256(pool_path.read_bytes()).hexdigest()},
        "model_path": str(args.trained.resolve()),
        "seed": SEED, "rows": chosen, "attempts_per_problem": ATTEMPTS,
        "max_tactic_steps": HORIZON, "max_new_tokens_per_attempt": TOKEN_BUDGET,
        "live_step_timeout_seconds": 30,
        "sampling": {"temperature": 0.6, "top_k": 32, "top_p": 1.0, "close_after_second_fence": True},
    }
    recovery = None
    if args.setup_retry:
        plan = json.loads(args.setup_retry.read_text())
        original = args.setup_retry_from or args.setup_retry.parent / "protected-test-2303"
        original_panel = (original / "panel.json").read_bytes()
        reference_panel = (args.setup_retry_reference_panel.read_bytes()
                           if args.setup_retry_reference_panel else original_panel)
        reference = json.loads(reference_panel)
        if (hashlib.sha256(reference_panel).hexdigest() != plan["original_panel_sha256"]
                or dict(reference, model_path=panel_receipt["model_path"]) != panel_receipt
                or json.loads(original_panel) != panel_receipt):
            raise SystemExit("Setup retry requires the pinned panel, original budget and this model's primary run")
        original_report = json.loads((original / "summary.json").read_text())
        unscored = {entry["problem_id"] for entry in original_report["root_rejections"]}
        contexts, excluded = plan["contexts"], plan["excluded"]
        if contexts.keys() & excluded.keys() or contexts.keys() | excluded.keys() != unscored:
            raise SystemExit("Setup retry plan must partition the original unscored problems")
        chosen = [dict(row, source_context=contexts[row["problem_id"]])
                  for row in chosen if row["problem_id"] in contexts]
        panel_receipt["rows"] = chosen
        panel_receipt["setup_retry_of"] = str(original)
        recovery = {"original": original_report, "excluded": excluded}
    write_json(output / "panel.json", panel_receipt)
    prior = {}
    if args.prior_output:
        if json.loads((args.prior_output / "panel.json").read_text()) != panel_receipt:
            raise SystemExit("The previous evaluation used a different panel or budget")
        if args.prior_arms == "base":
            previous = json.loads((args.prior_output / "summary.json").read_text())
            if Path(previous["model_paths"]["base"]).resolve() != args.base.resolve():
                raise SystemExit("The previous comparison used a different base checkpoint")
        for line in args.prior_log.read_text().splitlines():
            if not line.startswith('{"arm":'):
                continue
            record = json.loads(line)
            if args.prior_arms == "base" and record["arm"] != "base":
                continue
            prior[record["arm"]] = record
    roots = [args.mathlib / ".lake/build/lib", args.mathlib / ".lake/build/lib/lean"]
    for glob in (".lake/packages/*/.lake/build/lib", ".lake/packages/*/.lake/build/lib/lean"):
        roots.extend(sorted(args.mathlib.glob(glob)))
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(str(p) for p in roots if p.is_dir()),
               PATH=str(args.lean.parent) + os.pathsep + os.environ["PATH"],
               LEAN_SYSROOT=str(args.lean.parent.parent))
    ctx = SimpleNamespace(repl=args.repl, repl_env=env, timeout=30)
    prelude = HEADER + "set_option autoImplicit false\n"
    # The original external-source audit removed the default namespace opens.
    source_prelude = re.sub(r"(?m)^open .*\n", "", prelude)
    if recovery:
        prelude = source_prelude
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    if args.qwen35:
        tokenizer = TextTokenizer(tokenizer)
    fence_tail = StopStringCriteria(tokenizer, [FENCE])

    class StopAfterClosingFence(StoppingCriteria):
        def __init__(self, width):
            self.width = width
            self.first = None

        def __call__(self, input_ids, scores, **kwargs):
            hit = fence_tail(input_ids[:, self.width:], scores)
            if self.first is None:
                self.first = torch.zeros_like(hit, dtype=torch.bool)
            closed = hit & self.first
            self.first = self.first | hit
            return closed

    fence_control = tokenizer.encode("\n" + FENCE + "lean\nexact True.intro\n" + FENCE,
                                     add_special_tokens=False)
    stopper = StopAfterClosingFence(0)
    stops = [i for i in range(1, len(fence_control) + 1)
             if stopper(torch.tensor([fence_control[:i]]), None).item()]
    if stops != [len(fence_control)]:
        raise RuntimeError(f"Opening/closing fence control failed: {stops}")

    cold_check_lock = Lock()

    class Episode(LeanEpisode):
        # Reuse the repo's action parser, feedback, retries and repeated-state rules.
        # The private production checker is unavailable. Use a separate strict Lean process for the final proof.
        def _replay_path(self):
            body = "\n".join("  " + line for block in self.path for line in block.splitlines())
            name = self.task["name"]
            decl = "nonrec " + self.task["header"] + " := by\n" + body + "\n"
            code = prelude + self.task.get("source_prefix", "") + one_command_check(decl) + decl
            line = code.count("\n") + 1
            with cold_check_lock:
                messages, error = replay(args.lean, env, code + f"#print axioms {name}\n", 45)
            if error:
                return body, {"status": "rejected", "first_error": error}
            reports = [m["data"] for m in messages if m.get("pos", {}).get("line") == line
                       and m.get("severity") in {"information", "info"}]
            allowed = False
            if len(reports) == 1:
                report = str(reports[0])
                if report == f"'{name}' does not depend on any axioms":
                    allowed = True
                match = re.fullmatch(rf"'{re.escape(name)}' depends on axioms:\s*\[([^\]]*)\]", report)
                if match:
                    allowed = {part.strip() for part in match[1].split(",")} <= ALLOWED_AXIOMS
            return body, {"status": "accepted" if allowed else "rejected",
                          "first_error": None if allowed else "missing or disallowed axiom report"}

    def attach(repl, env_id, item):
        name = "test_" + re.sub(r"[^A-Za-z0-9_]", "_", item["problem_id"])
        header = f"theorem {name} {item['statement']}"
        prefix = item.get("source_context", {}).get("prefix", "")
        task = {"kind": "whole", "header": header, "given": "", "name": name, "source_prefix": prefix}
        universes, root = anonymous_header(header)
        if prefix:
            # The REPL saves the initial command environment for later tactics.
            # Load helpers first, then open the goal in that child environment.
            loaded, _, _ = repl.send({"cmd": prefix, "env": env_id}, 30)
            code, error = repl_output(loaded)
            if code or loaded.get("sorries"):
                return None, error or "source context contains a placeholder"
            env_id = loaded["env"]
        response, _, _ = repl.send({"cmd": universes + root + " := by\n  sorry", "env": env_id}, 30)
        code, error = repl_output(response)
        if code or len(response.get("sorries", [])) != 1:
            return None, error or "missing unique goal"
        episode = Episode(ctx, task, output, Counter(), version=2, horizon=HORIZON, max_tactics=1)
        episode.repl = repl
        episode.root = response["sorries"][0]
        episode.reset()
        return episode, None

    control = Episode(ctx, {"kind": "whole", "name": "eval_control",
                            "header": "theorem eval_control : True", "given": ""},
                      output, Counter(), version=2, horizon=HORIZON, max_tactics=1)
    for tactic, expected in (("exact True.intro", "accepted"), ("exact False.elim", "rejected")):
        control.path = [tactic]
        _, result = control._replay_path()
        if result["status"] != expected:
            raise RuntimeError(f"Final proof check failed its {expected} control: {result}")

    if recovery:
        # Confirm the observed missing context and its repair in the same REPL.
        sample_moves = {
            "r2353": "have check_context := (Icc 1 2023 : Finset ℕ)",
            "r2566": "have check_context := @d",
            "r3519": "have check_context := @ref",
        }
        repl = Repl(ctx, output / "lean.log")
        try:
            response, _, _ = repl.send({"cmd": prelude}, 120)
            error, detail = repl_output(response)
            if error:
                raise RuntimeError("Recovery control setup failed: " + detail)
            for item in chosen:
                if item["problem_id"] not in sample_moves:
                    continue
                baseline_item = dict(item, source_context={})
                before, reason = attach(repl, response["env"], baseline_item)
                after, error = attach(repl, response["env"], item)
                if before is not None or after is None:
                    raise RuntimeError(f"Unexpected context control on {item['problem_id']}: {reason!r}, {error!r}")
                move, _, _ = repl.send({"tactic": sample_moves[item["problem_id"]],
                                        "proofState": after.state}, 30)
                code, error = repl_output(move)
                if code or not move.get("goals") or move.get("sorries"):
                    raise RuntimeError(f"Context did not survive the live step on {item['problem_id']}: {error}")
                print(json.dumps({"setup_control": item["problem_id"], "without_context": reason,
                                  "with_context": "initial goal and live tactic verified"}, ensure_ascii=False), flush=True)
            fixture = {"problem_id": "context_fixture", "statement": ": contextFixtureValue = 2",
                       "source_context": {"prefix": "def contextFixtureValue : ℕ := 2\n"}}
            episode, error = attach(repl, response["env"], fixture)
            if episode is None:
                raise RuntimeError(f"Could not open context control: {error}")
            move = episode.step(FENCE + "lean\nrfl\n" + FENCE, 0.0)
            if not move["accepted"]:
                raise RuntimeError(f"Context did not survive complete proof verification: {move}")
            print("Context control passed live Lean, fresh Lean replay, and the axiom check.", flush=True)
        finally:
            close_repl(repl)

    def run_block(model, arm, block, index):
        repls = []
        pool = ThreadPoolExecutor(max_workers=args.repl_workers)
        try:
            env_ids = []
            def fresh():
                repl = Repl(ctx, output / "lean.log")
                try:
                    response, _, _ = repl.send({"cmd": prelude}, 120)
                    error, detail = repl_output(response)
                    if error:
                        raise RuntimeError("Lean setup failure: " + detail)
                    return repl, response["env"]
                except BaseException:
                    if repl.proc.poll() is None:
                        close_repl(repl)
                    raise

            for _ in range(args.repl_workers):
                repl, env_id = fresh()
                repls.append(repl)
                env_ids.append(env_id)
            tracks, failures = [], []
            by_id = {item["problem_id"]: item for item in block}

            def restore(worker):
                repl, env_id = fresh()
                repls[worker], env_ids[worker] = repl, env_id
                roots = {}
                from rl_components.environment import state_key
                for pending in tracks:
                    if pending["worker"] != worker or pending["stop"]:
                        continue
                    episode = pending["episode"]
                    problem = pending["problem_id"]
                    if problem not in roots:
                        root, reason = attach(repl, env_id, by_id[problem])
                        if root is None:
                            raise RuntimeError(f"Could not restore {problem}: {reason}")
                        roots[problem] = root
                    root = roots[problem]
                    frames = list(root.frames)
                    current, goals = root.state, root.goals
                    for tactic in episode.path:
                        response, _, _ = repl.send({"tactic": tactic, "proofState": current}, ctx.timeout)
                        error, detail = repl_output(response)
                        if error or response.get("sorries") or not response.get("goals"):
                            raise RuntimeError(f"Saved action did not restore: {problem}: {detail}")
                        current, goals = response["proofState"], response["goals"]
                        frames.append((current, list(goals), state_key(goals)))
                    if [frame[2] for frame in frames] != [frame[2] for frame in episode.frames]:
                        raise RuntimeError(f"Restored proof state differs: {problem}")
                    episode.repl, episode.root = repl, root.root
                    episode.frames, episode.state, episode.goals = frames, current, list(goals)

            for position, item in enumerate(block):
                worker = position % args.repl_workers
                try:
                    episode, reason = attach(repls[worker], env_ids[worker], item)
                except (TimeoutError, EOFError) as exc:
                    if not recovery:
                        raise
                    close_repl(repls[worker])
                    restore(worker)
                    episode, reason = None, f"Lean setup interrupted: {type(exc).__name__}"
                if episode is None:
                    failures.append({"problem_id": item["problem_id"], "error": reason})
                    continue
                for slot in range(ATTEMPTS):
                    tracks.append({"problem_id": item["problem_id"], "slot": slot + 1, "episode": episode._branch(),
                                   "worker": worker, "remaining": TOKEN_BUDGET, "actions": [],
                                   "accepted": False, "stop": None})

            for turn in range(HORIZON):
                inputs, active = [], []
                for track in tracks:
                    if track["stop"]:
                        continue
                    episode = track["episode"]
                    ids = None
                    for omit in range(len(episode.shown) + 1):
                        messages = [{"role": "user", "content": episode.observation(omit=omit)}]
                        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                        if len(ids) <= PROMPT_BUDGET:
                            break
                    if len(ids) > PROMPT_BUDGET:
                        track["stop"] = "prompt_limit"
                    else:
                        inputs.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
                        active.append(track)
                if not active:
                    break
                packed = tokenizer.pad(inputs, padding=True, return_tensors="pt").to("cuda")
                width = packed["input_ids"].shape[1]
                torch.manual_seed(SEED + index * 1000 + turn)
                with torch.inference_mode():
                    result = model.generate(**packed, do_sample=True, temperature=0.6, top_p=1.0, top_k=32,
                                            max_new_tokens=min(ACTION_BUDGET, max(t["remaining"] for t in active)),
                                            pad_token_id=tokenizer.pad_token_id,
                                            stopping_criteria=[StopAfterClosingFence(width)])
                by_worker = [[] for _ in repls]
                for ids, track in zip(result[:, width:].tolist(), active):
                    by_worker[track["worker"]].append((ids, track))

                def apply_moves(work):
                    worker, pairs = work
                    for ids, track in pairs:
                        budget = track["remaining"]
                        ids = ids[:budget]
                        eos = model.generation_config.eos_token_id
                        stop_ids = set(eos if isinstance(eos, list) else [eos])
                        end = next((i + 1 for i, tok in enumerate(ids) if tok in stop_ids or tok == tokenizer.pad_token_id), len(ids))
                        ids = ids[:end]
                        track["remaining"] -= len(ids)
                        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
                        if forbidden(text):
                            result = {"status": "forbidden_construct", "done": True, "accepted": False}
                        else:
                            result = track["episode"].step(text, 0.0)
                        status = result["status"]
                        track["actions"].append({"text": text, "status": status, "tokens": len(ids),
                                                 "error": result.get("error") or result.get("first_error")})
                        if status in {"timeout", "crash"}:
                            # End this attempt and restore only the other attempts on this worker.
                            track["stop"] = f"lean_{status}"
                            print(f"Lean {status} on {track['problem_id']}, slot {track['slot']}, "
                                  f"turn {turn + 1}; restoring worker {worker + 1}.", flush=True)
                            restore(worker)
                            continue
                        if result["accepted"]:
                            track["accepted"] = True
                            track["proof"] = result.get("proof_body")
                        if result["done"]:
                            track["stop"] = status
                        elif track["remaining"] <= 0:
                            track["stop"] = "token_budget"
                list(pool.map(apply_moves, enumerate(by_worker)))
                if turn in (3, 7, 11, 15):
                    print(f"{arm}: problems {index * BLOCK + 1}–{index * BLOCK + len(block)}, "
                          f"move {turn + 1}/{HORIZON}", flush=True)
            for track in tracks:
                track.pop("episode")
                track.pop("worker")
                track["stop"] = track["stop"] or "step_budget"
            return tracks, failures
        finally:
            pool.shutdown(wait=True)
            for repl in repls:
                if repl.proc.poll() is None:
                    close_repl(repl)

    report = {}
    start = time.monotonic()
    for arm, path in (("trained", args.trained),):
        model = model_class.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0",
                                                   local_files_only=True)
        model.eval()
        problems, rejects, status_counts = {}, [], Counter()
        with (output / f"{arm}.jsonl").open("x", encoding="utf-8") as raw:
            offset = 0
            if arm in prior:
                last = prior[arm]
                offset = last["panel_processed"]
                if not 0 < offset <= len(chosen) or (offset != len(chosen) and offset % BLOCK):
                    raise RuntimeError("Previous progress is not on a complete batch boundary")
                expected = {row["problem_id"] for row in chosen[:offset]}
                for line in (args.prior_output / f"{arm}.jsonl").read_text().splitlines():
                    trial = json.loads(line)
                    if trial["problem_id"] not in expected:
                        continue
                    cases = problems.setdefault(trial["problem_id"], {})
                    if trial["slot"] in cases:
                        raise RuntimeError("Previous evaluation has a duplicate attempt slot")
                    cases[trial["slot"]] = trial["accepted"]
                    status_counts.update(item["status"] for item in trial["actions"])
                    raw.write(line + "\n")
                if len(problems) != last["eligible"] or any(
                    len(slots) != ATTEMPTS for slots in problems.values()
                ):
                    raise RuntimeError("Previous progress does not match saved attempt records")
                rejects.extend({"problem_id": pid, "note": "could not start Lean in previous run"}
                               for pid in sorted(expected - problems.keys()))
                raw.flush()
                print(json.dumps(last), flush=True)
            for index in range(offset, len(chosen), BLOCK):
                block = chosen[index:index + BLOCK]
                trials, failures = run_block(model, arm, block, index // BLOCK)
                rejects.extend(failures)
                for trial in trials:
                    cases = problems.setdefault(trial["problem_id"], {})
                    cases[trial["slot"]] = trial["accepted"]
                    status_counts.update(item["status"] for item in trial["actions"])
                    raw.write(json.dumps(trial, ensure_ascii=False) + "\n")
                raw.flush()
                print(json.dumps({"arm": arm, "panel_processed": index + len(block), "eligible": len(problems),
                                  "solved_so_far": sum(any(slots.values()) for slots in problems.values())}), flush=True)
        if any(set(slots) != set(range(1, ATTEMPTS + 1)) for slots in problems.values()):
            raise RuntimeError("Missing attempt slots")
        report[arm] = {"problems": problems, "root_rejections": rejects, "action_outcomes": status_counts}
        del model
        gc.collect()
        torch.cuda.empty_cache()

    result = report["trained"]
    attempts_by_problem = result.pop("problems")
    selected_ids = {item["problem_id"] for item in chosen}
    eligible = set(attempts_by_problem)
    subsets = {**published, "unique_union": unique}
    scores = {}
    for label, ids in subsets.items():
        ids = ids & selected_ids
        used = ids & eligible
        first = sorted(pid for pid in used if attempts_by_problem[pid][1])
        four = sorted(pid for pid in used if any(attempts_by_problem[pid].values()))
        scores[label] = {
            "published": len(ids), "eligible": len(used),
            "solved_at_1": first, "solved_at_4": four,
            "pass_at_1": len(first) / len(used) if used else None,
            "pass_at_4": len(four) / len(used) if used else None,
        }
    summary = {"panel_size": len(chosen), "model_path": str(args.trained), "scores": scores,
               "root_rejections": result["root_rejections"], "action_outcomes": result["action_outcomes"],
               "seconds": time.monotonic() - start,
               "verifier": "live Lean proof states and fresh whole-proof replay with an axiom audit"}
    if recovery:
        primary, revised = recovery["original"]["scores"], {}
        for label, score in scores.items():
            before = primary[label]
            n = before["eligible"] + score["eligible"]
            first = sorted(set(before["solved_at_1"]) | set(score["solved_at_1"]))
            four = sorted(set(before["solved_at_4"]) | set(score["solved_at_4"]))
            revised[label] = {"published": before["published"], "eligible": n,
                              "solved_at_1": first, "solved_at_4": four,
                              "pass_at_1": len(first) / n if n else None,
                              "pass_at_4": len(four) / n if n else None}
        summary["scores_with_original"] = revised
        summary["not_retried"] = recovery["excluded"]
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
