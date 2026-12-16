#!/usr/bin/env python3
"""Repeat the matched terminal, teacher, and GRPO arms with the Exp 3 SFT model."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from unittest.mock import patch

import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from safetensors.torch import load_file

import grpo_curriculum as grpo
import revised_rl as revised
import rl_curriculum as original
from repeat_diagnostics import TextTokenizer
from rl_smoke import release_cuda
from teacher_audit import Teacher, digest

ARMS = ("terminal", "teacher", "teacher_local", "grpo")


def load(path, weights=None):
    model = AutoModelForMultimodalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True)
    model.requires_grad_(False)
    pattern = re.compile(r"^(.*\.layers\.(\d+)\.self_attn)\.([qv]_proj)$")
    projections = {}
    for name, module in model.named_modules():
        match = pattern.fullmatch(name)
        if match:
            projections.setdefault(int(match[2]), {})[name] = module
    layers = sorted(index for index, pair in projections.items() if len(pair) == 2)[-2:]
    if len(layers) != 2:
        raise RuntimeError("Expected two full-attention layers with Q and V projections")
    names = []
    for index in layers:
        for name, layer in projections[index].items():
            layer.float().requires_grad_(True)
            names.extend(f"{name}.{key}" for key, _ in layer.named_parameters())
    if weights is not None:
        if set(weights) != set(names):
            raise RuntimeError("Checkpoint projection names differ")
        model.load_state_dict(weights, strict=False)
    model.to("cuda").eval()
    return model, {key: model.get_parameter(key) for key in names}


def text_token_logprobs(model, move):
    prompt, action = move["prompt_ids"], move["action_ids"]
    ids = torch.tensor([prompt + action], device="cuda")
    positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
    hidden = model.model.language_model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                        position_ids=positions, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[:, -len(action)-1:-1]).float()[0]
    targets = ids[0, -len(action):]
    return logits.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)


def text_action_logprob(model, prompt_ids, action_ids, _torch):
    return text_token_logprobs(model, {"prompt_ids": prompt_ids, "action_ids": action_ids}).sum()


def grpo_update(model, params, groups, state, base, weights):
    moves, informative = [], 0
    for group in groups.values():
        advantages = grpo.group_advantages([float(a["solved"]) for a in group])
        informative += any(advantages)
        for attempt, advantage in zip(group, advantages):
            attempt["advantage"] = advantage
            n = sum(len(m["action_ids"]) for m in attempt["actions"])
            if advantage and n:
                moves.extend((m, advantage, n) for m in attempt["actions"] if m["action_ids"])
    grpo.cache_logprobs(model, moves, "old", score=text_token_logprobs)
    if weights is None:
        for move, _, _ in moves:
            move["sft"] = move["old"]
    elif moves:
        anchor, anchor_params = load(base)
        grpo.cache_logprobs(anchor, moves, "sft", score=text_token_logprobs)
        del anchor, anchor_params
    weights, state, stats = grpo.optimize(model, params, state, moves, informative * original.TRIES,
                                         score=text_token_logprobs)
    return weights, state, dict(informative_groups=informative, optimizer_passes=stats)


def write_attempts(path, groups):
    stats = Counter()
    with path.open("w") as stream:
        for pid, group in groups.items():
            for slot, attempt in enumerate(group, 1):
                stats["completed"] += attempt["solved"]
                for move in attempt["actions"]:
                    stats[move["record"]["lean_result"]] += 1
                    for key in ("prompt_ids", "action_ids", "sft", "old"):
                        move.pop(key, None)
                    if "teacher" not in move:
                        for key in ("before", "after", "proof_so_far"):
                            move["record"].pop(key)
                stream.write(json.dumps(dict(problem_id=pid, slot=slot, **attempt), ensure_ascii=False) + "\n")
    return dict(stats)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "output", "export"):
        ap.add_argument("--"+key, type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--arm", choices=ARMS, required=True)
    opts = ap.parse_args()
    root = opts.project / "abhinav"
    base = root / "exp3/run-2313/student/final"
    source = root / "exp4/curriculum-2397/inputs.json"
    frozen = json.loads(source.read_text())
    cases = frozen["cases"]
    old_metrics = [json.loads(p.read_text())[0] for p in sorted(source.parent.glob("round-*/metrics.json"))]
    if len(cases) != 256 or len(old_metrics) != 8:
        raise RuntimeError("Expected the frozen 256-theorem curriculum")
    excluded = {pid for row in old_metrics for pid in row["censored"]}
    if digest(root / "exp4/teacher_audit.py") != frozen["audit"]["code_sha256"]:
        raise RuntimeError("Pinned teacher prompt changed")
    settings = dict(arm=opts.arm, curriculum_sha256=digest(source), checkpoint=str(base),
                    weights_sha256=digest(base/"model.safetensors"), exclude=sorted(excluded),
                    seed=original.SEED, lr=original.LR)
    receipt = opts.output / "inputs.json"
    weights, optimizer, start = None, None, 0
    finished = opts.output / "training_complete.json"
    if opts.resume:
        if json.loads(receipt.read_text()) != settings:
            raise RuntimeError("Saved inputs do not match")
        commits = sorted(opts.output.glob("round-*/commit.pt"))
        if finished.is_file():
            start = len(cases) // original.ROUND_SIZE
            final = opts.output / f"round-{start:02d}" / "projections.safetensors"
            if digest(final) != json.loads(finished.read_text())["projection_sha256"]:
                raise RuntimeError("Final saved projections changed")
            weights = load_file(final)
        elif commits:
            committed = torch.load(commits[-1], map_location="cpu", weights_only=True)
            weights, optimizer, start = committed["weights"], committed["optimizer"], committed["round"]
    else:
        opts.output.mkdir()
        receipt.write_text(json.dumps(settings, indent=2)+"\n")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    runner = original.Rollouts(opts.project, opts.output, TextTokenizer(tok), recover_lean=True)
    try:
        for offset in range(start * original.ROUND_SIZE, len(cases), original.ROUND_SIZE):
            chunk = cases[offset:offset+original.ROUND_SIZE]
            rnd = offset//original.ROUND_SIZE+1
            out = opts.output/f"round-{rnd:02d}"
            out.mkdir(exist_ok=True)
            runner.reset()
            model, params = load(base, weights)
            groups = {}
            for i, case in enumerate(chunk):
                if case["problem_id"] not in excluded:
                    seed = original.SEED+(offset+i)*32
                    try:
                        group = runner.group(model, case, seed)
                    except (TimeoutError, EOFError):
                        runner.reset()
                        group = runner.group(model, case, seed)
                    groups[case["problem_id"]] = group
                if (i+1)%8 == 0:
                    print(json.dumps(dict(event="sampling", arm=opts.arm, round=rnd, n=i+1)), flush=True)
            rates = {}
            if opts.arm in {"teacher", "teacher_local"}:
                del model, params
                release_cuda()
                teacher = Teacher(opts.project)
                if opts.arm == "teacher":
                    original.score(teacher, groups)
                else:
                    rates = revised.rate(teacher, groups)
                del teacher
                release_cuda()
                model, params = load(base, weights)
            if opts.arm == "grpo":
                weights, optimizer, stats = grpo_update(model, params, groups, optimizer, base, weights)
            else:
                update = revised.update if opts.arm == "teacher_local" else original.update
                # The two saved REINFORCE recipes import this scorer at update time.
                # Scope the Qwen3.5 override to this update and leave their objectives intact.
                with patch("rl_components.objectives.action_logprob", new=text_action_logprob):
                    weights, optimizer, stats = update(model, params, groups, optimizer)
            # This is the same precision used for the exported DEV model.
            original.save_weights(out/"projections.safetensors",
                                  {key: value.to(torch.bfloat16) for key, value in weights.items()})
            del model, params
            release_cuda()
            metrics = dict(round=rnd, states=len(groups), phase=chunk[0]["phase"], **rates, **stats,
                           outcomes=write_attempts(out/"attempts.jsonl",groups))
            (out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
            tmp = out / "commit.tmp"
            torch.save(dict(round=rnd, weights=weights, optimizer=optimizer), tmp)
            tmp.replace(out / "commit.pt")
            if rnd > 1:
                (opts.output / f"round-{rnd-1:02d}/commit.pt").unlink(missing_ok=True)
            print(json.dumps(dict(event="checkpoint", arm=opts.arm, **metrics)), flush=True)
    finally:
        runner.resources.close()
    model = AutoModelForMultimodalLM.from_pretrained(base,dtype=torch.bfloat16,local_files_only=True)
    model.load_state_dict(weights, strict=False)
    model.save_pretrained(opts.export)
    tok.save_pretrained(opts.export)
    final_round = opts.output / f"round-{len(cases)//original.ROUND_SIZE:02d}"
    done = finished.with_suffix(".tmp")
    done.write_text(json.dumps(dict(projection_sha256=digest(final_round/"projections.safetensors")))+"\n")
    done.replace(finished)
    (final_round / "commit.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
