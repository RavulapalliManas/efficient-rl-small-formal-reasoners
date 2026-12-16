#!/usr/bin/env python3
"""Compare terminal and teacher rewards on a shared 256-theorem TRAIN curriculum."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sqlite3

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, StopStringCriteria

from rl_smoke import ARMS, ClosingFence, FENCE, MAX_TOKENS, TRIES, load_student, release_cuda, whole_proof
from teacher_audit import Lean, Teacher, digest, feedback_record, teacher_bonus

SEED = 4256
LR = 1e-5
ROUND_SIZE = 32
HORIZONS = {"late_prefix": 4, "short_prefix": 6, "theorem_start": 8}
COUNTS = {"late_prefix": 64, "short_prefix": 64, "theorem_start": 128}
TOTAL_TOKENS = 512
LIVE_TIMEOUT = 60


def curriculum(project):
    data = project / "full-train/data"
    manifest = json.loads((data / "manifest.json").read_text())
    path = data / "sft_train.jsonl"
    if digest(path) != manifest["training_files"][path.name]:
        raise RuntimeError("SFT fitting export differs from the frozen manifest")
    by_problem = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            by_problem.setdefault(row["problem_id"], []).append(row)
    ordered = sorted(by_problem, key=lambda pid: hashlib.sha256(f"{SEED}:{pid}".encode()).digest())
    selected, used = [], set()
    with sqlite3.connect((data / "traces.sqlite3").as_uri() + "?mode=ro") as db:
        inputs = json.loads(db.execute("SELECT value FROM meta WHERE key='inputs'").fetchone()[0])
        if inputs != manifest["inputs"]:
            raise RuntimeError("Verified trace database and fitting export disagree")
        for phase, count in COUNTS.items():
            cases = []
            for pid in ordered:
                if pid in used:
                    continue
                proof = json.loads(db.execute("SELECT payload FROM results WHERE id=?", (pid,)).fetchone()[0])
                if proof["status"] != "verified":
                    raise RuntimeError(f"Unverified training case: {pid}")
                steps = proof["steps"]
                index = {"late_prefix": len(steps)-3, "short_prefix": 1, "theorem_start": 0}[phase]
                if (phase == "late_prefix" and index < 1) or (phase == "short_prefix" and len(steps) < 4):
                    continue
                row = next((r for r in by_problem[pid] if r["step"] == index + 1), None)
                if not row:
                    continue
                if row["messages"] != steps[index]["messages"] or row["proof_id"] != proof["proof_id"]:
                    raise RuntimeError(f"Trace mismatch for {pid}")
                header = row["messages"][0]["content"].split("\n" + FENCE + "lean\n", 1)[1].split(
                    "\n  -- supplied lines", 1)[0].removesuffix(" := by")
                cases.append(dict(problem_id=pid, proof_id=row["proof_id"], header=header,
                                  prefix=[s["action"] for s in steps[:index]], before=steps[index]["before"],
                                  reference_steps=len(steps), phase=phase, horizon=HORIZONS[phase]))
                used.add(pid)
                if len(cases) == count:
                    break
            if len(cases) != count:
                raise RuntimeError(f"Only {len(cases)} cases in {phase}")
            selected.extend(cases)
    return selected, manifest["inputs"]


class Rollouts:
    def __init__(self, project, output, tokenizer, *, recover_lean=False):
        self.project, self.output, self.tokenizer = project, output, tokenizer
        self.recover_lean = recover_lean
        self.criterion = StopStringCriteria(tokenizer, [FENCE])
        self.resources = ExitStack()
        self.open()

    def open(self):
        for attribute in ("lean", "check"):
            lean = Lean(self.project, self.output)
            self.resources.callback(lean.close, lean.repl)
            setattr(self, attribute, lean)

    def reset(self):
        self.resources.close()
        self.open()

    def restore_active_tracks(self, case, tracks):
        # A restarted REPL assigns new proof-state IDs. Replay each survivor
        # up to its last accepted move before checking any more generated moves.
        while True:
            self.reset()
            try:
                for track in tracks:
                    if track["stop"]:
                        continue
                    state, _ = self.lean.restore(case)
                    for action in track["accepted"]:
                        reply = self.lean.send({"tactic": self.lean.wrap(action), "proofState": state},
                                               LIVE_TIMEOUT)
                        if self.lean.code(reply)[0] or reply.get("sorries") or not reply.get("goals"):
                            raise RuntimeError(f"Could not replay accepted move for {case['problem_id']}")
                        state = reply["proofState"]
                    if track["accepted"] and self.lean.key(reply["goals"]) != self.lean.key(track["goals"]):
                        raise RuntimeError(f"Restored goal differs for {case['problem_id']}")
                    track["state"] = state
            except (TimeoutError, EOFError) as exc:
                # Leave this sibling unsuccessful too if its accepted prefix
                # cannot be recovered. The next restart restores the others.
                self.stop_interrupted(case, track, tracks, exc, "restore")
            else:
                return

    def stop_interrupted(self, case, track, tracks, error, stage):
        status = "lean_timeout" if isinstance(error, TimeoutError) else "lean_crash"
        track["stop"] = status if stage != "restore" else f"{status}_during_restore"
        slot = next(i for i, candidate in enumerate(tracks, 1) if candidate is track)
        print(json.dumps(dict(event=track["stop"], problem_id=case["problem_id"],
                              slot=slot, stage=stage)), flush=True)
        return track["stop"]

    def batch(self, model, prompts, maximum, seed):
        tok = self.tokenizer
        packed = tok.pad([{"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in prompts],
                         return_tensors="pt").to("cuda")
        width = packed.input_ids.shape[-1]
        stopper = ClosingFence(self.criterion, width)
        torch.manual_seed(seed)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(**packed, do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
                                 max_new_tokens=maximum, pad_token_id=tok.pad_token_id,
                                 stopping_criteria=[stopper])
        eos = model.generation_config.eos_token_id
        ending = set(eos if isinstance(eos, list) else [eos]) | {tok.pad_token_id}
        for sampled, closed in zip(ids[:, width:].tolist(), stopper.closed_at.tolist()):
            end = next((i + 1 for i, item in enumerate(sampled) if item in ending), len(sampled))
            yield sampled[:min(end, closed or end)]

    def group(self, model, case, seed):
        from rl_components.actions import parse_action
        from rl_components.environment import forbidden
        from rl_components.observations import render_observation

        state, history = self.lean.restore(case)
        tracks = [dict(state=state, history=set(history), goals=case["before"], accepted=[],
                       error="", failed=[], actions=[], remaining=TOTAL_TOKENS,
                       stop=None, solved=False) for _ in range(TRIES)]
        task = dict(kind="whole", header=case["header"], given="")
        for turn in range(case["horizon"]):
            active, prompts = [], []
            for track in tracks:
                if track["stop"]:
                    continue
                shown = case["prefix"] + track["accepted"]
                for omit in range(len(shown) + 1):
                    prompt = render_observation(task, shown, track["goals"], track["error"], track["failed"],
                                                case["horizon"] - turn, 1, omit=omit)
                    ids = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                             tokenize=True, add_generation_prompt=True)
                    if len(ids) <= 2048:
                        active.append(track)
                        prompts.append(ids)
                        break
                else:
                    track["stop"] = "prompt_limit"
            if not active:
                break
            maximum = min(MAX_TOKENS, max(t["remaining"] for t in active))
            actions = self.batch(model, prompts, maximum, seed + turn)
            for track, ids, sampled in zip(active, prompts, actions):
                if track["stop"]:
                    continue
                sampled = sampled[:track["remaining"]]
                track["remaining"] -= len(sampled)
                text = self.tokenizer.decode(sampled, skip_special_tokens=True).strip()
                parsed = parse_action(text, 1).get("tactics")
                action = parsed[0] if parsed else text
                live_case = dict(case, prefix=case["prefix"] + track["accepted"], before=track["goals"])
                after, error = None, None
                if not parsed:
                    status, error = "format_error", "Could not parse a single Lean move"
                elif forbidden(text) or forbidden(action):
                    status, error = "forbidden", "Forbidden Lean construct"
                else:
                    stage = "tactic"
                    try:
                        reply = self.lean.send({"tactic": self.lean.wrap(action), "proofState": track["state"]},
                                               LIVE_TIMEOUT)
                        code, error = self.lean.code(reply)
                        after = reply.get("goals")
                        if code or reply.get("sorries") or after is None:
                            status = "rejected"
                        elif not after:
                            stage = "whole_proof"
                            track["solved"] = whole_proof(self.check, live_case, action)
                            status = "accepted" if track["solved"] else "replay_rejected"
                            track["stop"] = status
                        elif self.lean.key(after) in track["history"]:
                            status, error = "unchanged_or_repeated", "Lean came back to a goal already seen"
                        else:
                            status = "changed"
                            track["state"] = reply["proofState"]
                            track["history"].add(self.lean.key(after))
                            track["goals"] = after
                            track["accepted"].append(action)
                            track["failed"] = []
                    except (TimeoutError, EOFError) as exc:
                        if not self.recover_lean:
                            raise
                        status = self.stop_interrupted(case, track, tracks, exc, stage)
                        after, error = None, f"Lean interrupted during {stage}: {type(exc).__name__}"
                        self.restore_active_tracks(case, tracks)
                if status not in {"changed", "accepted"}:
                    track["failed"].append(action)
                track["error"] = (error or "")[:600] if status not in {"changed", "accepted"} else ""
                record = feedback_record(live_case, action, (status, after, error))
                track["actions"].append(dict(prompt_ids=ids, action_ids=sampled,
                                             generated=text, record=record))
                if track["remaining"] <= 0:
                    track["stop"] = track["stop"] or "token_budget"
        return [dict(actions=t["actions"], solved=t["solved"], stop=t["stop"] or "move_budget",
                     bonus=0.0) for t in tracks]


def score(teacher, groups):
    cache = {}
    for pid, group in groups.items():
        for trajectory in group:
            checked = 0
            for action in trajectory["actions"]:
                if action["record"]["lean_result"] != "changed":
                    continue
                if checked == 2:
                    break
                checked += 1
                record = action["record"]
                key = json.dumps(record, ensure_ascii=False, sort_keys=True)
                if key not in cache:
                    cache[key] = teacher.judge(record)
                action["teacher"] = cache[key]
                bonus = teacher_bonus(record, action["teacher"]["judgment"])
                if bonus:
                    trajectory["bonus"] = bonus
                    break


def update(model, params, groups, state):
    from rl_components.objectives import LeaveOneOutObjective, action_logprob

    opt = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0)
    if state:
        opt.load_state_dict(state)
    opt.zero_grad(set_to_none=True)
    objective = LeaveOneOutObjective()
    informative, loss_sum, norm = 0, 0.0, 0.0
    for group in groups.values():
        rewards = [float(try_["solved"]) + try_["bonus"] for try_ in group]
        advantages = [a[0] for a in objective.advantages([[r] for r in rewards])]
        informative += len(set(rewards)) > 1
        for trajectory, reward, advantage in zip(group, rewards, advantages):
            trajectory.update(reward=reward, advantage=advantage)
            if not advantage:
                continue
            for action in trajectory["actions"]:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logp = action_logprob(model, action["prompt_ids"], action["action_ids"], torch)
                    loss = -advantage * logp / (len(groups) * TRIES)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite policy loss")
                loss.backward()
                loss_sum += float(loss.detach())
    if informative:
        norm = float(torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True))
        opt.step()
    weights = {name: value.detach().cpu() for name, value in params.items()}
    state = opt.state_dict()
    for slot in state["state"].values():
        for key, tensor in slot.items():
            slot[key] = tensor.cpu()
    return weights, state, dict(informative_groups=informative, loss=loss_sum, gradient_norm=norm)


def save_weights(path, weights):
    temp = path.with_suffix(".tmp")
    save_file(weights, temp)
    temp.replace(path)


def export_models(base, tokenizer, weights, output):
    for arm in ARMS:
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
        model.load_state_dict(weights[arm], strict=False)
        model.save_pretrained(output / arm)
        tokenizer.save_pretrained(output / arm)
        del model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for path in ("project", "output", "export"):
        ap.add_argument("--" + path, type=Path, required=True)
    ap.add_argument("--resume", action="store_true", help="Resume after the last committed round in --output")
    args = ap.parse_args()
    base = args.project / "full-train/student/final"
    cases, sources = curriculum(args.project)
    audit = json.loads((args.project / "abhinav/exp4/audit-2379/summary.json").read_text())
    if (audit["code_sha256"] != digest(Path(__file__).with_name("teacher_audit.py"))
            or audit["changed_bonused"] < 2 or audit["valid_json"] < 27
            or any(audit[key] for key in ("rejected_bonused", "unchanged_or_repeated_bonused", "irrelevant_control_bonused"))):
        raise RuntimeError("Pinned teacher audit gate failed")
    receipt = dict(student=str(base), student_weights_sha256=digest(base / "model.safetensors"),
                   sources=sources, audit=audit, seed=SEED, lr=LR, rounds=len(cases)//ROUND_SIZE,
                   round_size=ROUND_SIZE, attempts=TRIES, max_action_tokens=MAX_TOKENS,
                   max_attempt_tokens=TOTAL_TOKENS, live_timeout=LIVE_TIMEOUT, cases=cases,
                   runner_sha256=digest(Path(__file__)))
    receipt_path = args.output / "inputs.json"
    if args.resume:
        if json.loads(receipt_path.read_text()) != receipt:
            raise RuntimeError("Cannot resume: recorded inputs differ")
        commits = sorted(args.output.glob("round-*/commit.pt"))
        if commits:
            resume = torch.load(commits[-1], map_location="cpu", weights_only=True, mmap=True)
        else:
            resume = {}
    else:
        args.output.mkdir()
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
        resume = {}
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    weights = resume.get("weights", dict.fromkeys(ARMS))
    state = resume.get("optimizer", dict.fromkeys(ARMS))
    start_round = resume.get("round", 0)
    print(json.dumps(dict(event="curriculum", counts=COUNTS, resume_after=start_round)), flush=True)
    runner = Rollouts(args.project, args.output, tokenizer)
    try:
        for start in range(start_round * ROUND_SIZE, len(cases), ROUND_SIZE):
            number = start // ROUND_SIZE + 1
            chunk = cases[start:start + ROUND_SIZE]
            out = args.output / f"round-{number:02d}"
            out.mkdir(exist_ok=True)
            groups = {arm: {} for arm in ARMS}
            censored = {}
            for arm in ARMS:
                runner.reset()
                model, params = load_student(base, weights[arm])
                for index, case in enumerate(chunk):
                    pid = case["problem_id"]
                    if pid in censored:
                        continue
                    try:
                        groups[arm][pid] = runner.group(model, case, SEED + (start + index) * 32)
                    except (TimeoutError, EOFError) as exc:
                        censored[pid] = f"{arm}: {type(exc).__name__}"
                        runner.reset()
                    if index % 8 == 7 or pid in censored:
                        print(json.dumps(dict(event="rollout", round=number, arm=arm,
                                              processed=index + 1, censored=censored)), flush=True)
                del model, params
                release_cuda()
            for pid in censored:
                for arm in ARMS:
                    groups[arm].pop(pid, None)
            if len(groups["terminal"]) < 24 or groups["terminal"].keys() != groups["teacher"].keys():
                raise RuntimeError("Too many failed Lean checks or unpaired training groups")
            teacher = Teacher(args.project)
            score(teacher, groups["teacher"])
            del teacher
            release_cuda()
            metrics = []
            with (out / "attempts.jsonl").open("w") as stream:
                for arm in ARMS:
                    model, params = load_student(base, weights[arm])
                    weights[arm], state[arm], stats = update(model, params, groups[arm], state[arm])
                    save_weights(out / f"{arm}.safetensors", weights[arm])
                    del model, params
                    release_cuda()
                    outcomes = Counter()
                    trajectories = [attempt for group in groups[arm].values() for attempt in group]
                    for pid, group in groups[arm].items():
                        for slot, attempt in enumerate(group, 1):
                            for action in attempt["actions"]:
                                outcomes[action["record"]["lean_result"]] += 1
                                action.pop("prompt_ids")
                                action.pop("action_ids")
                                if "teacher" not in action:
                                    action["record"].pop("before")
                                    action["record"].pop("after")
                                    action["record"].pop("proof_so_far")
                            stream.write(json.dumps(dict(arm=arm, problem_id=pid, slot=slot, **attempt),
                                                    ensure_ascii=False) + "\n")
                    metrics.append(dict(round=number, phase=chunk[0]["phase"], arm=arm,
                                        states=len(groups[arm]), attempts=len(trajectories),
                                        completed=sum(t["solved"] for t in trajectories),
                                        teacher_positive=sum(bool(t["bonus"]) for t in trajectories),
                                        outcomes=dict(outcomes), censored=censored, **stats))
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            tmp = out / "commit.tmp"
            torch.save(dict(round=number, weights=weights, optimizer=state), tmp)
            tmp.replace(out / "commit.pt")
            if number > 1:
                (args.output / f"round-{number-1:02d}/commit.pt").unlink(missing_ok=True)
            for row in metrics:
                print(json.dumps(dict(event="round_complete", **row)), flush=True)
    finally:
        runner.resources.close()
    export_models(base, tokenizer, weights, args.export)


if __name__ == "__main__":
    main()
