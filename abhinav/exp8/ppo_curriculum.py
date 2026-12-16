#!/usr/bin/env python3
"""Train Qwen3.5 with terminal-reward PPO on the frozen Lean curriculum."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import load_file
from transformers import AutoModelForMultimodalLM, AutoTokenizer

import rl_curriculum as curriculum
from grpo_curriculum import BETA, CLIP, PASSES
from ppo_smoke import grad_norm, load_replayable_policy, optimizer_for, policy_loss, policy_tokens, predict, snapshot
from repeat_diagnostics import TextTokenizer, save
from rl_smoke import release_cuda
from teacher_audit import digest

GAE_LAMBDA = 0.95


def advantages(values, reward):
    """A finite proof attempt has no value after its last move."""
    result = []
    future_value = advantage = 0.0
    rewards = [0.0] * (len(values) - 1) + [reward]
    for value, immediate in zip(reversed(values), reversed(rewards)):
        advantage = immediate + future_value - value + GAE_LAMBDA * advantage
        result.append(advantage)
        future_value = value
    return list(reversed(result))


def score_rollouts(groups, model, critic, anchor, tokenizer):
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    for group in groups.values():
        for attempt in group:
            moves = attempt["actions"]
            for move in moves:
                ids = policy_tokens(move["action_ids"], eos, tokenizer.pad_token_id)
                move["action_ids"] = ids
                prompt = move["prompt_ids"]
                value, logp = predict(model, critic, prompt, ids)
                value, logp = value.detach(), logp.detach()
                with torch.no_grad():
                    ref = logp if anchor is model else predict(anchor, critic, prompt, ids)[1]
                if not (torch.isfinite(value) and torch.isfinite(logp).all() and torch.isfinite(ref).all()):
                    raise RuntimeError("Non-finite rollout score")
                move.update(value=float(value), old=logp.cpu(), sft=ref.cpu())
            reward = float(attempt["solved"])
            for move, advantage in zip(moves, advantages([m["value"] for m in moves], reward)):
                move["advantage"] = advantage
                move["return"] = reward


def optimize(groups, model, params, critic, optimizer):
    attempts = [attempt for group in groups.values() for attempt in group]
    passes = []
    for epoch in range(PASSES):
        optimizer.zero_grad(set_to_none=True)
        policy_total = value_total = replay_error = 0.0
        clipped_tokens = total_tokens = 0
        for attempt in attempts:
            moves = attempt["actions"]
            action_tokens = sum(len(move["action_ids"]) for move in moves)
            for move in moves:
                value, logp = predict(model, critic, move["prompt_ids"], move["action_ids"])
                old = move["old"].to(logp.device)
                ref = move["sft"].to(logp.device)
                actor, clipped = policy_loss(logp, old, move["advantage"], ref)
                actor = actor * (logp.numel() / max(1, action_tokens))
                value_loss = (value - move["return"]).square() / len(moves)
                loss = (actor + 0.5 * value_loss) / len(attempts)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite PPO loss")
                if epoch == 0 and logp.numel():
                    replay_error = max(replay_error, float((logp.detach() - old).abs().max()))
                loss.backward()
                policy_total += float(actor.detach()) / len(attempts)
                value_total += float(value_loss.detach()) / len(attempts)
                total_tokens += logp.numel()
                clipped_tokens += clipped
        if epoch == 0 and replay_error > 0.002:
            raise RuntimeError(f"Behavior score replay differed by {replay_error:.6g}")
        actor_grad = grad_norm([param.grad for param in params.values()])
        critic_grad = grad_norm([param.grad for param in critic.parameters()])
        norm = float(torch.nn.utils.clip_grad_norm_([*params.values(), *critic.parameters()], 1.0,
                                                    error_if_nonfinite=True))
        optimizer.step()
        result = dict(pass_number=epoch + 1, policy_loss=policy_total, value_loss=value_total,
                      actor_gradient_norm=actor_grad, critic_gradient_norm=critic_grad, gradient_norm=norm,
                      clipped_tokens=clipped_tokens, policy_tokens=total_tokens)
        if epoch == 0:
            result["max_behavior_replay_error"] = replay_error
        passes.append(result)
        print(json.dumps(dict(event="optimizer_pass", **result)), flush=True)
    return passes


def write_attempts(path, groups):
    outcomes = Counter()
    with path.open("w") as output:
        for problem, group in groups.items():
            for slot, attempt in enumerate(group, 1):
                logs = []
                for move in attempt["actions"]:
                    record = move["record"]
                    outcomes[record["lean_result"]] += 1
                    logs.append(dict(generated=move["generated"], lean_result=record["lean_result"],
                                     lean_error=record["lean_error"], tokens=len(move["action_ids"]),
                                     value=move["value"], advantage=move["advantage"], reward=move["return"]))
                output.write(json.dumps(dict(problem_id=problem, slot=slot, solved=attempt["solved"],
                                             stop=attempt["stop"], moves=logs), ensure_ascii=False) + "\n")
    return dict(outcomes)


def cpu_optimizer_state(optimizer):
    packed = optimizer.state_dict()
    # PyTorch's packed state shares each slot dictionary with the live optimizer.
    # Build new slots so checkpointing cannot move Adam's running moments off CUDA.
    return {
        **packed,
        "state": {index: {key: tensor.detach().to(device="cpu", copy=True)
                          for key, tensor in slot.items()}
                  for index, slot in packed["state"].items()},
    }


def train(project, output, export, resume, curriculum_arm=None):
    started = monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(curriculum.SEED)
    root = project / "abhinav"
    base = root / "exp3/run-2313/student/final"
    source = root / "exp4/curriculum-2397/inputs.json"
    grpo_receipt = json.loads((root / "exp8/full-rl-2443/grpo/inputs.json").read_text())
    cases = json.loads(source.read_text())["cases"]
    hashes = dict(curriculum_sha256=digest(source), weights_sha256=digest(base / "model.safetensors"))
    if (len(cases) != 256 or str(base) != grpo_receipt["checkpoint"]
            or any(grpo_receipt[key] != value for key, value in hashes.items())):
        raise RuntimeError("SFT weights or the frozen curriculum differ from GRPO")
    excluded = set(grpo_receipt["exclude"])
    if len(excluded) != 2 or not excluded <= {case["problem_id"] for case in cases}:
        raise RuntimeError("The two frozen curriculum exclusions changed")
    rounds = len(cases) // curriculum.ROUND_SIZE
    receipt = dict(arm="ppo", checkpoint=str(base), exclude=sorted(excluded), **hashes,
                   states=len(cases) - len(excluded), seed=curriculum.SEED, tries=curriculum.TRIES,
                   learning_rate=curriculum.LR, passes=PASSES, clip=CLIP, sft_kl=BETA,
                   discount=1.0, gae_lambda=GAE_LAMBDA, value_loss_weight=0.5,
                   linear_attention="Transformers PyTorch reference kernels")
    parent_commit = None
    rollout_seed = curriculum.SEED
    if curriculum_arm:
        parent = root / "exp8/ppo-full"
        prior = json.loads((parent / "inputs.json").read_text())
        projection = parent / "round-08/projections.safetensors"
        completion = json.loads((parent / "training_complete.json").read_text())
        if (any(prior[key] != value for key, value in hashes.items())
                or sorted(excluded) != prior["exclude"]
                or digest(projection) != completion["projection_sha256"]):
            raise RuntimeError("Saved parent PPO policy or training data changed")
        parent_commit = projection.with_name("commit.pt")
        rollout_seed += 100000
        receipt.update(arm=curriculum_arm, parent_checkpoint=str(parent_commit),
                       parent_checkpoint_sha256=digest(parent_commit), seed=rollout_seed,
                       optimizer_start="fresh in both arms", sft_reference_examples=(
                           len(cases) - len(excluded) if curriculum_arm == "sft_then_ppo" else 0))
    receipt_path = output / "inputs.json"
    finished = output / "training_complete.json"
    first_round, previous = 1, None
    saved_projections = output / f"round-{rounds:02d}/projections.safetensors"
    if resume:
        if json.loads(receipt_path.read_text()) != receipt:
            raise RuntimeError("Resume inputs differ")
        commits = sorted(output.glob("round-*/commit.pt"))
        if finished.is_file():
            if digest(saved_projections) != json.loads(finished.read_text())["projection_sha256"]:
                raise RuntimeError("Final saved projections changed")
            first_round = rounds + 1
        elif commits:
            previous = commits[-1]
            first_round = int(previous.parent.name.split("-")[1]) + 1
    else:
        output.mkdir()
        save(receipt_path, receipt)
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token

    if first_round <= rounds:
        source_commit = previous or parent_commit
        initial = torch.load(source_commit, map_location="cpu", weights_only=True) if source_commit else None
        model, params = load_replayable_policy(base, initial["policy"] if initial else None)
        critic = torch.nn.Linear(model.model.language_model.config.hidden_size, 1, device="cuda")
        optimizer = optimizer_for(params, critic)
        if initial:
            critic.load_state_dict(initial["critic"])
            if previous:
                if initial["round"] != first_round - 1:
                    raise RuntimeError("Resume checkpoint round does not match its directory")
                optimizer.load_state_dict(initial["optimizer"])
                print(json.dumps(dict(event="resumed", previous_round=first_round - 1)), flush=True)
            elif initial["round"] != 8:
                raise RuntimeError("The parent checkpoint must be the final PPO round")
            del initial
        else:
            with torch.no_grad():
                critic.weight.zero_()
                critic.bias.fill_(0.5)
        if curriculum_arm == "sft_then_ppo" and not previous:
            sft_start = output / "sft-start.safetensors"
            if sft_start.is_file():
                model.load_state_dict(load_file(sft_start), strict=False)
            else:
                from curriculum_sft import run_sft
                run_sft(project, output, model, params, critic, tok,
                        [case for case in cases if case["problem_id"] not in excluded])
        anchor = None
        runner = curriculum.Rollouts(project, output, TextTokenizer(tok), recover_lean=True)
        try:
            for number in range(first_round, rounds + 1):
                round_start = monotonic()
                offset = (number - 1) * curriculum.ROUND_SIZE
                chunk = cases[offset:offset + curriculum.ROUND_SIZE]
                dest = output / f"round-{number:02d}"
                dest.mkdir(exist_ok=True)
                if number != first_round:
                    runner.reset()
                groups = {}
                for index, case in enumerate(chunk):
                    if case["problem_id"] not in excluded:
                        seed = rollout_seed + (offset + index) * 32
                        try:
                            group = runner.group(model, case, seed)
                        except (TimeoutError, EOFError):
                            runner.reset()
                            group = runner.group(model, case, seed)
                        groups[case["problem_id"]] = group
                    if (index + 1) % 8 == 0:
                        print(json.dumps(dict(event="sampling", round=number, states=index + 1)), flush=True)

                if (number > 1 or curriculum_arm) and anchor is None:
                    anchor, _ = load_replayable_policy(base)
                    anchor.requires_grad_(False)
                score_rollouts(groups, model, critic, model if anchor is None else anchor, tok)
                passes = optimize(groups, model, params, critic, optimizer)
                weights = snapshot(params)
                if not curriculum_arm or number in {4, rounds}:
                    curriculum.save_weights(dest / "projections.safetensors",
                                            {key: value.bfloat16() for key, value in weights.items()})
                metrics = dict(round=number, phase=chunk[0]["phase"], states=len(groups),
                               verified_proofs=sum(int(a["solved"]) for g in groups.values() for a in g),
                               attempts=sum(len(g) for g in groups.values()),
                               action_outcomes=write_attempts(dest / "attempts.jsonl", groups),
                               optimizer_passes=passes, seconds=round(monotonic() - round_start, 1),
                               peak_cuda_gib=round(torch.cuda.max_memory_allocated() / 1024**3, 3))
                save(dest / "metrics.json", metrics)
                temp = dest / "commit.tmp"
                torch.save(dict(round=number, policy=weights, critic=snapshot(dict(critic.named_parameters())),
                                optimizer=cpu_optimizer_state(optimizer)), temp)
                committed = dest / "commit.pt"
                temp.replace(committed)
                if previous:
                    previous.unlink()
                previous = committed
                print(json.dumps(dict(event="checkpoint", **metrics)), flush=True)
        finally:
            runner.resources.close()
        del model, params, optimizer, critic, anchor
        release_cuda()

    weights = load_file(saved_projections)
    model = AutoModelForMultimodalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
    model.load_state_dict(weights, strict=False)
    model.save_pretrained(export)
    tok.save_pretrained(export)
    if not finished.is_file():
        completion = dict(projection_sha256=digest(saved_projections), seconds=round(monotonic() - started, 1))
        if curriculum_arm:
            final_commit = saved_projections.with_name("commit.pt")
            committed = torch.load(final_commit, map_location="cpu", weights_only=True)
            float_checkpoint = output / "final-policy-critic.pt"
            temporary = float_checkpoint.with_suffix(".tmp")
            torch.save({key: committed[key] for key in ("round", "policy", "critic")}, temporary)
            temporary.replace(float_checkpoint)
            completion["policy_critic_sha256"] = digest(float_checkpoint)
        temp = finished.with_suffix(".tmp")
        save(temp, completion)
        temp.replace(finished)
    if curriculum_arm:
        float_checkpoint = output / "final-policy-critic.pt"
        completion = json.loads(finished.read_text())
        if digest(float_checkpoint) != completion["policy_critic_sha256"]:
            raise RuntimeError("Finished policy and critic weights changed")
        saved_projections.with_name("commit.pt").unlink(missing_ok=True)


def dev_controls(previous, previous_log, output, projection):
    """Map finished GRPO and SFT attempts to the evaluator's reusable controls."""
    reference = json.loads((previous / "summary.json").read_text())
    if not (reference["panel_size"] == 96 and reference["new_live_lean_timeout"] == 120
            and reference["recover_lean"]):
        raise RuntimeError("GRPO and SFT were evaluated with different settings")
    mapped = {"grpo": "base", "sft": "sft"}
    output.mkdir()
    for prior, arm in mapped.items():
        (output / f"{arm}.jsonl").symlink_to(previous / f"{prior}.jsonl")
    (output / "panel.json").symlink_to(previous / "panel.json")
    reference["scores"] = {arm: reference["scores"][prior] for prior, arm in mapped.items()}
    reference["model_paths"] = dict(base=str(projection), sft=reference["model_paths"]["sft"])
    save(output / "summary.json", reference)
    with (output / "progress.log").open("w") as stream:
        for line in previous_log.read_text().splitlines():
            if not line.startswith('{"arm":'):
                continue
            progress = json.loads(line)
            if progress["arm"] in mapped:
                progress["arm"] = mapped[progress["arm"]]
                stream.write(json.dumps(progress) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    learning = commands.add_parser("train")
    for flag in ("project", "output", "export"):
        learning.add_argument("--" + flag, type=Path, required=True)
    learning.add_argument("--resume", action="store_true")
    learning.add_argument("--curriculum-arm", choices=("sft_then_ppo", "ppo_only"))
    reuse = commands.add_parser("controls")
    for flag in ("previous", "previous-log", "output", "projection"):
        reuse.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    kwargs = vars(args).copy()
    command = kwargs.pop("command")
    (train if command == "train" else dev_controls)(**kwargs)
