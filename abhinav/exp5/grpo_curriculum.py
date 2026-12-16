#!/usr/bin/env python3
"""Terminal-reward GRPO over the saved interactive Lean curriculum."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import rl_curriculum
from rl_curriculum import LR, ROUND_SIZE, SEED, TRIES, Rollouts, save_weights
from rl_smoke import load_student, release_cuda
from teacher_audit import digest

CLIP = 0.2
BETA = 0.04
PASSES = 2


def group_advantages(outcomes):
    mean = sum(outcomes) / len(outcomes)
    std = math.sqrt(sum((value - mean) ** 2 for value in outcomes) / len(outcomes))
    return [(value - mean) / std if std else 0.0 for value in outcomes]


def token_logprobs(model, move):
    ids = torch.tensor(move["prompt_ids"] + move["action_ids"], device="cuda")[None]
    targets = ids[0, -len(move["action_ids"]):]
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(targets) + 1).logits[0, :-1]
    return logits.float().log_softmax(-1).gather(1, targets[:, None]).squeeze(1)


def cache_logprobs(model, moves, key, score=token_logprobs):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for move, _, _ in moves:
            move[key] = score(model, move).cpu()


def optimize(model, params, state, moves, informative_trajectories, score=token_logprobs):
    optimizer = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0)
    if state is not None:
        optimizer.load_state_dict(state)
    totals = []
    for _ in range(PASSES):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        clipped_tokens, total_tokens, kl_sum = 0, 0, 0.0
        for move, advantage, trajectory_length in moves:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                new = score(model, move)
                ratio = (new - move["old"].to(new.device)).exp()
                clipped = ratio.clamp(1.0 - CLIP, 1.0 + CLIP)
                # KL keeps the updated policy close to the fixed SFT reference.
                delta = move["sft"].to(new.device) - new
                kl = delta.expm1() - delta
                objective = torch.minimum(ratio * advantage, clipped * advantage) - BETA * kl
                loss = -objective.sum() / (informative_trajectories * trajectory_length)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite GRPO loss")
            loss.backward()
            loss_sum += float(loss.detach())
            clipped_tokens += int((ratio.detach() != clipped.detach()).sum())
            total_tokens += ratio.numel()
            kl_sum += float(kl.detach().sum())
        if moves:
            norm = float(torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True))
            optimizer.step()
        else:
            norm = 0.0
        totals.append(dict(loss=loss_sum, gradient_norm=norm, tokens=total_tokens,
                           clipping_fraction=clipped_tokens / total_tokens if total_tokens else 0.0,
                           mean_kl=kl_sum / total_tokens if total_tokens else 0.0))
    state = optimizer.state_dict()
    for slot in state["state"].values():
        for key, tensor in slot.items():
            slot[key] = tensor.cpu()
    return {name: value.detach().cpu() for name, value in params.items()}, state, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "output", "export"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    reference = args.project / "abhinav/exp4/curriculum-2397"
    prior = json.loads((reference / "inputs.json").read_text())
    base = Path(prior["student"])
    cases = prior["cases"]
    expected_rounds = len(cases) // ROUND_SIZE
    original = [json.loads(p.read_text())[0] for p in sorted(reference.glob("round-*/metrics.json"))]
    if (digest(base / "model.safetensors") != prior["student_weights_sha256"]
            or prior["attempts"] != TRIES or prior["seed"] != SEED
            or prior["lr"] != LR or len(cases) != 256 or len(original) != expected_rounds):
        raise RuntimeError("The reference baseline or curriculum changed")
    excluded = {pid for row in original for pid in row["censored"]}
    receipt = dict(source=str(reference), source_sha256=digest(reference / "inputs.json"), excluded=sorted(excluded),
                   student=str(base), student_sha256=prior["student_weights_sha256"], seed=SEED, lr=LR,
                   clip=CLIP, beta=BETA, passes=PASSES, source_code_sha256=digest(Path(__file__)),
                   rollout_code_sha256=digest(Path(rl_curriculum.__file__)))
    path = args.output / "inputs.json"
    weights, state, start = None, None, 0
    if args.resume:
        if json.loads(path.read_text()) != receipt:
            raise RuntimeError("Run inputs differ")
        commits = sorted(args.output.glob("round-*/commit.pt"))
        if commits:
            last = torch.load(commits[-1], map_location="cpu", weights_only=True, mmap=True)
            weights, state, start = last["weights"], last["optimizer"], last["round"] * ROUND_SIZE
    else:
        args.output.mkdir()
        path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(dict(event="curriculum", theorems=len(cases), excluded=sorted(excluded),
                          resume_after=start // ROUND_SIZE)), flush=True)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    runner = Rollouts(args.project, args.output, tok)
    try:
        for offset in range(start, len(cases), ROUND_SIZE):
            number = offset // ROUND_SIZE + 1
            chunk = cases[offset:offset + ROUND_SIZE]
            out = args.output / f"round-{number:02d}"
            out.mkdir(exist_ok=True)
            runner.reset()
            model, params = load_student(base, weights)
            groups = {}
            for index, case in enumerate(chunk):
                pid = case["problem_id"]
                if pid not in excluded:
                    seed = SEED + (offset + index) * 32
                    try:
                        group = runner.group(model, case, seed)
                    except (TimeoutError, EOFError):
                        runner.reset()
                        group = runner.group(model, case, seed)
                    groups[pid] = group
                if (index + 1) % 8 == 0:
                    print(json.dumps(dict(event="rollout", round=number, processed=index + 1)), flush=True)
            if len(groups) != original[number - 1]["states"]:
                raise RuntimeError("The arms must use the same training states")
            moves = []
            informative = 0
            for group in groups.values():
                advantages = group_advantages([float(a["solved"]) for a in group])
                informative += any(advantages)
                for attempt, advantage in zip(group, advantages):
                    attempt["advantage"] = advantage
                    n = sum(len(move["action_ids"]) for move in attempt["actions"])
                    if advantage and n:
                        moves.extend((move, advantage, n) for move in attempt["actions"] if move["action_ids"])
            # Keep rollout-model probabilities fixed through both optimization passes.
            cache_logprobs(model, moves, "old")
            if weights is None:
                for move, _, _ in moves:
                    move["sft"] = move["old"]
            elif moves:
                reference_model, reference_params = load_student(base, None)
                cache_logprobs(reference_model, moves, "sft")
                del reference_model, reference_params
                release_cuda()
            weights, state, stats = optimize(model, params, state, moves, informative * TRIES)
            save_weights(out / "grpo.safetensors", weights)
            del model, params
            release_cuda()
            outcomes = Counter()
            passed = 0
            with (out / "attempts.jsonl").open("w") as stream:
                for pid, group in groups.items():
                    for slot, attempt in enumerate(group, 1):
                        passed += attempt["solved"]
                        for move in attempt["actions"]:
                            record = move["record"]
                            outcomes[record["lean_result"]] += 1
                            for key in ("before", "after", "proof_so_far"):
                                record.pop(key)
                            for key in ("prompt_ids", "action_ids", "old", "sft"):
                                move.pop(key, None)
                        stream.write(json.dumps(dict(problem_id=pid, slot=slot, **attempt),
                                                ensure_ascii=False) + "\n")
            metrics = dict(round=number, phase=chunk[0]["phase"], states=len(groups),
                           attempts=len(groups)*TRIES, completed=passed, informative_groups=informative,
                           outcomes=dict(outcomes), optimizer_passes=stats, optimizer_updates=PASSES if moves else 0)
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
