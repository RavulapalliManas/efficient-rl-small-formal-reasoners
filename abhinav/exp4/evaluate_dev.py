#!/usr/bin/env python3
"""Compare two students on the same DEV problems using live Lean feedback."""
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
    ap.add_argument("--recover-lean", action="store_true", help="Stop interrupted attempts and restore their worker")
    ap.add_argument("--qwen35", action="store_true", help="Use the Exp 3 text-only Qwen3.5 model interface")
    ap.add_argument("--extra-model", action="append", default=[], metavar="ARM=PATH",
                    help="Evaluate an additional checkpoint with the same panel and settings")
    ap.add_argument("--sft", type=Path, help="Evaluate an untouched SFT checkpoint as a third arm")
    ap.add_argument("--limit", type=int, default=96)
    ap.add_argument("--lean-timeout", type=int, default=30, help="Live Lean tactic timeout in seconds")
    ap.add_argument("--repl-workers", type=int, default=1)
    ap.add_argument("--prior-output", type=Path, help="Reuse complete batches from an interrupted evaluation")
    ap.add_argument("--prior-log", type=Path, help="Progress log for --prior-output")
    ap.add_argument("--prior-arms", choices=("base", "both", "controls"), default="both",
                    help="Select prior arms to reuse. Controls are base and sft.")
    args = ap.parse_args()
    if args.lean_timeout < 1:
        ap.error("--lean-timeout must be positive")
    if not 1 <= args.repl_workers <= 3:
        ap.error("use 1 to 3 Lean processes")
    if args.prior_arms == "controls" and not (args.sft and args.prior_output):
        ap.error("controls require --sft and --prior-output")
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

    source = args.repo / "data/exp031_splits_v4/dev.jsonl"
    source_rows = [json.loads(line) for line in source.read_text().splitlines()]
    if not 1 <= args.limit <= len(source_rows):
        ap.error("limit must be between 1 and the DEV split size")
    chosen = panel(source_rows, args.limit)
    panel_receipt = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "seed": SEED, "rows": chosen,
        "attempts_per_problem": ATTEMPTS, "max_tactic_steps": HORIZON, "max_new_tokens_per_attempt": TOKEN_BUDGET,
        "sampling": {"temperature": 0.6, "top_k": 32, "top_p": 1.0, "close_after_second_fence": True},
    }
    write_json(output / "panel.json", panel_receipt)
    prior = {}
    reference = None
    if args.prior_output:
        if json.loads((args.prior_output / "panel.json").read_text()) != panel_receipt:
            raise SystemExit("The previous evaluation used a different panel or budget")
        if args.prior_arms == "base":
            previous = json.loads((args.prior_output / "summary.json").read_text())
            if Path(previous["model_paths"]["base"]).resolve() != args.base.resolve():
                raise SystemExit("The previous comparison used a different base checkpoint")
        if args.prior_arms == "controls":
            reference = json.loads((args.prior_output / "summary.json").read_text())
            if (reference["panel_size"] != len(chosen)
                    or reference["new_live_lean_timeout"] != args.lean_timeout
                    or Path(reference["model_paths"]["sft"]).resolve() != args.sft.resolve()):
                raise SystemExit("Reference panel size, timeout or SFT checkpoint differs")
        for line in args.prior_log.read_text().splitlines():
            if not line.startswith('{"arm":'):
                continue
            record = json.loads(line)
            if args.prior_arms == "base" and record["arm"] != "base":
                continue
            if args.prior_arms == "controls" and record["arm"] not in {"base", "sft"}:
                continue
            prior[record["arm"]] = record
        if reference and any(prior.get(key, {}).get("panel_processed") != len(chosen)
                             for key in ("base", "sft")):
            raise SystemExit("Expected complete terminal-only and SFT records")
    roots = [args.mathlib / ".lake/build/lib", args.mathlib / ".lake/build/lib/lean"]
    for glob in (".lake/packages/*/.lake/build/lib", ".lake/packages/*/.lake/build/lib/lean"):
        roots.extend(sorted(args.mathlib.glob(glob)))
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(str(p) for p in roots if p.is_dir()),
               PATH=str(args.lean.parent) + os.pathsep + os.environ["PATH"],
               LEAN_SYSROOT=str(args.lean.parent.parent))
    ctx = SimpleNamespace(repl=args.repl, repl_env=env, timeout=args.lean_timeout)
    prelude = HEADER + "set_option autoImplicit false\n"
    tokenizer = AutoTokenizer.from_pretrained(args.sft if reference else args.base, local_files_only=True, padding_side="left")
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
            code = prelude + one_command_check(decl) + decl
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
        name = "dev_" + re.sub(r"[^A-Za-z0-9_]", "_", item["problem_id"])
        header = f"theorem {name} {item['statement']}"
        task = {"kind": "whole", "header": header, "given": "", "name": name}
        universes, root = anonymous_header(header)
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
                episode, reason = attach(repls[worker], env_ids[worker], item)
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
                        if status in {"crash", "timeout"}:
                            if not args.recover_lean:
                                raise RuntimeError(f"Interrupted live REPL on {track['problem_id']}: {status}")
                            track["stop"] = f"lean_{status}"
                            print(f"{arm}: Lean {status} on {track['problem_id']}, slot {track['slot']}; "
                                  f"restoring worker {worker + 1}.", flush=True)
                            if repls[worker].proc.poll() is None:
                                close_repl(repls[worker])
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
    model_paths = {"base": args.base, "trained": args.trained}
    if args.sft:
        model_paths["sft"] = args.sft
    start = time.monotonic()
    for spec in args.extra_model:
        arm, sep, path = spec.partition("=")
        if not sep or not re.fullmatch(r"[a-z][a-z0-9_]*", arm) or not path or arm in model_paths:
            ap.error(f"Invalid or duplicate extra model: {spec}")
        model_paths[arm] = Path(path)
    for arm, path in model_paths.items():
        model = None
        if prior.get(arm, {}).get("panel_processed") != len(chosen):
            model = model_class.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0",
                                                       local_files_only=True).eval()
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

    eligible = set(report["base"]["problems"])
    if not eligible or any(eligible != set(result["problems"]) for result in report.values()):
        raise RuntimeError("Arms have different eligible problems or none")
    stats = {}
    for arm, result in report.items():
        proofs = result.pop("problems")
        result.update(eligible=len(eligible), pass_at_1=sum(slots[1] for slots in proofs.values()) / len(eligible),
                      pass_at_4=sum(any(slots.values()) for slots in proofs.values()) / len(eligible),
                      solved_at_1=sorted(k for k, slots in proofs.items() if slots[1]),
                      solved_at_4=sorted(k for k, slots in proofs.items() if any(slots.values())))
        stats[arm] = result
    if reference:
        for arm in ("base", "sft"):
            for key in ("eligible", "pass_at_1", "pass_at_4", "solved_at_1", "solved_at_4", "action_outcomes"):
                if stats[arm][key] != reference["scores"][arm][key]:
                    raise RuntimeError(f"Reused {arm} results differ: {key}")
    both = set(stats["base"]["solved_at_4"]) & set(stats["trained"]["solved_at_4"])
    summary = {"panel_size": len(chosen), "model_paths": {arm: str(path) for arm, path in model_paths.items()},
               "scores": stats, "both_solved_at_4": sorted(both), "seconds": time.monotonic() - start,
               "verifier": "live Lean REPL plus fresh nonrecursive Lean replay, single declaration and axiom audit",
               "production_checker_loaded": False, "new_live_lean_timeout": args.lean_timeout,
               "recover_lean": args.recover_lean}
    if reference:
        summary["reused_arms"] = ["base", "sft"]
        summary["reference_summary"] = str(args.prior_output / "summary.json")
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
