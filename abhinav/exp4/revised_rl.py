#!/usr/bin/env python3
"""Re-run the teacher arm with move-local credit on the frozen 2397 curriculum."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rl_curriculum import LR, MAX_TOKENS, ROUND_SIZE, SEED, TRIES, Rollouts, save_weights
from rl_smoke import load_student, release_cuda
from teacher_audit import Teacher, digest, teacher_bonus


def hypothesis_types(goals):
    """Read the types of named local facts, ignoring names and wrapping."""
    facts = set()
    for goal in goals:
        current = None
        for line in goal.splitlines():
            if not line.strip():
                continue
            if line.lstrip().startswith(("⊢", "case ")):
                if current:
                    facts.add(" ".join(current.split()))
                current = None
                continue
            match = re.match(r"^\S+(?: [^\s:]+)*\s+:\s+(.*)$", line)
            if match:
                if current:
                    facts.add(" ".join(current.split()))
                current = match[1]
            elif current is not None and line[0].isspace():
                current += " " + line.strip()
        if current:
            facts.add(" ".join(current.split()))
    return facts


def copied_fact(record, judgment):
    quote = judgment.get("evidence") or ""
    # The original gate already requires an exact new line from Lean.
    if quote.lstrip().startswith("⊢") or " : " not in quote:
        return False
    quoted_type = quote.split(" : ", 1)[1]
    return (" ".join(quoted_type.split()) in hypothesis_types(record["before"])
            or hypothesis_types(record["after"]) <= hypothesis_types(record["before"])
            and {g.split("⊢", 1)[-1] for g in record["after"]}
                == {g.split("⊢", 1)[-1] for g in record["before"]})


def rate(teacher, groups):
    cache = {}
    counts = Counter()
    for group in groups.values():
        for attempt in group:
            seen = 0
            for move in attempt["actions"]:
                record = move["record"]
                if record["lean_result"] != "changed":
                    continue
                if seen == 2:
                    break
                seen += 1
                key = json.dumps(record, ensure_ascii=False, sort_keys=True)
                if key not in cache:
                    cache[key] = teacher.judge(record)
                move["teacher"] = cache[key]
                j = move["teacher"]["judgment"]
                bonus = teacher_bonus(record, j)
                if not bonus:
                    continue
                if copied_fact(record, j):
                    move["bonus_blocked"] = "copied_fact"
                    counts["copied_fact_blocked"] += 1
                    continue
                move["local_bonus"] = bonus
                counts["bonused_attempts"] += 1
                break
    counts["teacher_queries"] = len(cache)
    return dict(counts)


def weighted_moves(group, objective):
    endings = [float(attempt["solved"]) for attempt in group]
    advantages = [item[0] for item in objective.advantages([[r] for r in endings])]
    for attempt, advantage in zip(group, advantages):
        attempt["terminal_advantage"] = advantage
        for move in attempt["actions"]:
            # The teacher signal never changes the weight of another generated move.
            weight = advantage + move.get("local_bonus", 0.0)
            move["weight"] = weight
            yield move, weight


def update(model, params, groups, state):
    from rl_components.objectives import LeaveOneOutObjective, action_logprob

    opt = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0)
    if state is not None:
        opt.load_state_dict(state)
    opt.zero_grad(set_to_none=True)
    objective = LeaveOneOutObjective()
    n_moves, loss_value, norm = 0, 0.0, 0.0
    for group in groups.values():
        for move, weight in weighted_moves(group, objective):
            if not weight:
                continue
            n_moves += 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logp = action_logprob(model, move["prompt_ids"], move["action_ids"], torch)
                loss = -weight * logp / (len(groups) * TRIES)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite policy loss")
            loss.backward()
            loss_value += float(loss.detach())
    if n_moves:
        norm = float(torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True))
        opt.step()
    weights = {name: value.detach().cpu() for name, value in params.items()}
    state = opt.state_dict()
    for slot in state["state"].values():
        for key, tensor in slot.items():
            slot[key] = tensor.cpu()
    return weights, state, dict(weighted_moves=n_moves, loss=loss_value, gradient_norm=norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "output", "export"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    reference = args.project / "abhinav/exp4/curriculum-2397"
    frozen = json.loads((reference / "inputs.json").read_text())
    base = Path(frozen["student"])
    if digest(base / "model.safetensors") != frozen["student_weights_sha256"]:
        raise RuntimeError("SFT checkpoint hash differs from the original run")
    if digest(Path(__file__).with_name("teacher_audit.py")) != frozen["audit"]["code_sha256"]:
        raise RuntimeError("Teacher prompt or gate changed since the original audit")
    cases = frozen["cases"]
    old_rounds = [json.loads(f.read_text()) for f in sorted(reference.glob("round-*/metrics.json"))]
    if (len(cases) != 256 or len(old_rounds) != 8 or frozen["round_size"] != ROUND_SIZE
            or frozen["seed"] != SEED or frozen["lr"] != LR or frozen["attempts"] != TRIES):
        raise RuntimeError("Unexpected frozen curriculum settings")
    excluded = {pid for rows in old_rounds for pid in rows[0]["censored"]}
    receipt = dict(reference=str(reference), original_inputs_sha256=digest(reference / "inputs.json"),
                   teacher_code_sha256=digest(Path(__file__).with_name("teacher_audit.py")),
                   code_sha256=digest(Path(__file__)), excluded=sorted(excluded),
                   student_weights_sha256=frozen["student_weights_sha256"])
    path = args.output / "inputs.json"
    weights, state, start = None, None, 0
    if args.resume:
        if json.loads(path.read_text()) != receipt:
            raise RuntimeError("Resume receipt differs")
        commits = sorted(args.output.glob("round-*/commit.pt"))
        if commits:
            last = torch.load(commits[-1], weights_only=True, mmap=True, map_location="cpu")
            weights, state, start = last["weights"], last["optimizer"], last["round"] * ROUND_SIZE
    else:
        args.output.mkdir()
        path.write_text(json.dumps(receipt, indent=2) + "\n")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    print(json.dumps(dict(event="curriculum", theorem_count=len(cases), excluded=sorted(excluded),
                          resume_after=start // ROUND_SIZE, original_inputs=receipt["original_inputs_sha256"])),
          flush=True)
    runner = Rollouts(args.project, args.output, tok)
    try:
        for offset in range(start, len(cases), ROUND_SIZE):
            number = offset // ROUND_SIZE + 1
            chunk = cases[offset:offset + ROUND_SIZE]
            out = args.output / f"round-{number:02d}"
            out.mkdir(exist_ok=True)
            model, params = load_student(base, weights)
            runner.reset()
            groups = {}
            for index, case in enumerate(chunk):
                pid = case["problem_id"]
                if pid not in excluded:
                    seed = SEED + (offset + index) * 32
                    try:
                        group = runner.group(model, case, seed)
                    except (TimeoutError, EOFError):
                        runner.reset()
                        # Preserve the matched training panel. A second infrastructure
                        # failure stops the job at its last committed round.
                        group = runner.group(model, case, seed)
                    groups[pid] = group
                if index % 8 == 7:
                    print(json.dumps(dict(event="rollout", round=number, processed=index + 1)), flush=True)
            del model, params
            release_cuda()
            teacher = Teacher(args.project)
            rates = rate(teacher, groups)
            del teacher
            release_cuda()
            model, params = load_student(base, weights)
            weights, state, stats = update(model, params, groups, state)
            save_weights(out / "teacher.safetensors", weights)
            del model, params
            release_cuda()
            outcomes = Counter()
            completed = 0
            terminal_signal = 0
            bonused_states = 0
            with (out / "attempts.jsonl").open("w") as stream:
                for pid, group in groups.items():
                    terminal_signal += len({a["solved"] for a in group}) > 1
                    bonused_states += any("local_bonus" in m for a in group for m in a["actions"])
                    for slot, attempt in enumerate(group, 1):
                        completed += attempt["solved"]
                        for move in attempt["actions"]:
                            outcomes[move["record"]["lean_result"]] += 1
                            move.pop("prompt_ids")
                            move.pop("action_ids")
                            if "teacher" not in move:
                                for key in ("before", "after", "proof_so_far"):
                                    move["record"].pop(key)
                        stream.write(json.dumps(dict(problem_id=pid, slot=slot, **attempt), ensure_ascii=False) + "\n")
            metrics = dict(round=number, phase=chunk[0]["phase"], states=len(groups),
                           attempts=len(groups) * TRIES, completed=completed,
                           terminal_signal_states=terminal_signal, bonused_states=bonused_states,
                           outcomes=dict(outcomes), **rates, **stats)
            (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
            tmp = out / "commit.tmp"
            torch.save(dict(round=number, weights=weights, optimizer=state), tmp)
            tmp.replace(out / "commit.pt")
            if number > 1:
                (args.output / f"round-{number-1:02d}/commit.pt").unlink(missing_ok=True)
            print(json.dumps(dict(event="round_complete", **metrics)), flush=True)
    finally:
        runner.resources.close()
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
    model.load_state_dict(weights, strict=False)
    model.save_pretrained(args.export)
    tok.save_pretrained(args.export)


if __name__ == "__main__":
    main()
