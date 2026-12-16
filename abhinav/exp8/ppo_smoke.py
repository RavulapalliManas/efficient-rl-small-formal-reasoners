#!/usr/bin/env python3
"""Test a PPO policy and value update on the frozen one-move TRAIN smoke panel."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    torch_causal_conv1d_update, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
)

from grpo_curriculum import BETA, CLIP, PASSES
from repeat_diagnostics import TextTokenizer, save
from repeat_rl import load
from rl_curriculum import LR
from rl_smoke import GROUPS_PER_ROUND, MAX_TOKENS, ROUNDS, SEED, TRIES, release_cuda, sample_groups
from teacher_audit import Lean, digest, verified_cases


def policy_tokens(sampled, eos, pad):
    """Keep a sampled EOS once and discard structural padding."""
    for i, token in enumerate(sampled):
        if token in eos:
            return sampled[:i + 1]
        if token == pad:
            return sampled[:i]
    return sampled


def predict(model, critic, prompt, action):
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        ids = torch.tensor([prompt + action], device="cuda")
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        hidden = model.model.language_model(
            input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=positions, use_cache=False,
        ).last_hidden_state[0]
        # The value sees the state before the action. The policy scores generated tokens only.
        value = critic(hidden[len(prompt) - 1]).float().squeeze()
        if not action:
            return value, value.new_empty(0)
        logits = model.lm_head(hidden[len(prompt) - 1:-1]).float()
        targets = ids[0, len(prompt):]
        logp = logits.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
    return value, logp


def policy_loss(logp, old, advantage, reference=None):
    if not logp.numel():
        return logp.sum(), 0
    ratio = (logp - old).exp()
    clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
    # The smoke's sole rollout batch came directly from SFT.
    delta = (old if reference is None else reference) - logp
    kl = delta.expm1() - delta
    loss = -(torch.minimum(ratio * advantage, clipped * advantage) - BETA * kl).mean()
    return loss, int((ratio.detach() != clipped.detach()).sum())


def snapshot(projections):
    return {name: param.detach().cpu().clone() for name, param in projections.items()}


def grad_norm(grads):
    return float(torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in grads])))


def optimizer_for(projections, critic):
    return torch.optim.AdamW([*projections.values(), *critic.parameters()], lr=LR, weight_decay=0.0)


def load_replayable_policy(base, weights=None):
    model, projections = load(base, weights)
    # The fused linear-attention path varied across identical CUDA forwards.
    # Use the Transformers reference kernels for sampling, scoring and reload.
    for module in model.model.language_model.modules():
        if hasattr(module, "chunk_gated_delta_rule"):
            module.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
            module.fused_recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule
            module.causal_conv1d_fn = None
            module.causal_conv1d_update = torch_causal_conv1d_update
    return model, projections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = monotonic()
    root = args.project / "abhinav"
    base = root / "exp3/run-2313/student/final"
    original = root / "exp4/run-2379/inputs.json"
    receipt = json.loads(original.read_text())
    cases = list(verified_cases(args.project, "sft_train.jsonl", ROUNDS * GROUPS_PER_ROUND))
    cases_ids = [{key: case[key] for key in ("problem_id", "step", "proof_id")} for case in cases]
    if len(cases) != 24 or cases_ids != receipt["cases"]:
        raise RuntimeError("The frozen 24-state TRAIN panel changed")
    weight_hash = digest(base / "model.safetensors")
    if weight_hash != "5021de177046f905043b89ab37df4cfb7118ad50ae57c25ba86cc82770065c98":
        raise RuntimeError("The starting SFT model changed")

    args.output.mkdir()
    settings = dict(checkpoint=str(base), weights_sha256=weight_hash, panel_sha256=digest(original),
                    cases=cases_ids, seed=SEED, tries=TRIES, moves=1, max_action_tokens=MAX_TOKENS,
                    learning_rate=LR, passes=PASSES, clip=CLIP, sft_kl=BETA)
    save(args.output / "inputs.json", settings)

    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model, projections = load_replayable_policy(base)
    hidden_size = model.model.language_model.config.hidden_size
    critic = torch.nn.Linear(hidden_size, 1, device="cuda")
    with torch.no_grad():
        critic.weight.zero_()
        critic.bias.fill_(0.5)
    start_policy = snapshot(projections)
    start_critic = snapshot(dict(critic.named_parameters()))
    opt = optimizer_for(projections, critic)
    groups = []
    with ExitStack() as resources:
        lean = Lean(args.project, args.output)
        resources.callback(lean.close, lean.repl)
        check = Lean(args.project, args.output)
        resources.callback(check.close, check.repl)
        for offset in range(0, len(cases), GROUPS_PER_ROUND):
            groups.extend(sample_groups(model, TextTokenizer(tok), lean, check,
                                        cases[offset:offset + GROUPS_PER_ROUND], SEED + offset))
            print(json.dumps(dict(event="sampled", states=len(groups))), flush=True)

    rewards = [set(row["terminal"] for row in group) for group in groups]
    mixed = sum(group == {0.0, 1.0} for group in rewards)
    failed = sum(group == {0.0} for group in rewards)
    if not mixed or not failed or any(len(group) != TRIES for group in groups):
        raise RuntimeError("Smoke panel did not exercise both mixed-reward and all-failure groups")

    rows = [row for group in groups for row in group]
    eos = set(model.generation_config.eos_token_id)
    pad = tok.pad_token_id
    edge_prompt = rows[0]["prompt_ids"]
    eos_first = next(iter(eos))
    pad_only = -1  # Distinct padding sentinel for the synthetic pad-first check.
    assert policy_tokens([pad_only, eos_first], eos, pad_only) == []
    assert policy_tokens([eos_first, pad, pad], eos, pad) == [eos_first]
    with torch.no_grad():
        for tokens, expected in (([], 0), ([eos_first], 1)):
            value, logp = predict(model, critic, edge_prompt, tokens)
            loss, _ = policy_loss(logp, logp, 0.5)
            assert logp.numel() == expected and torch.isfinite(value) and torch.isfinite(loss)

    # Score the frozen behavior policy through the same forward path as the
    # update. Detach immediately so each rollout stores scores, not a graph.
    for row in rows:
        row["action_ids"] = policy_tokens(row["action_ids"], eos, pad)
        value, logp = predict(model, critic, row["prompt_ids"], row["action_ids"])
        if not (torch.isfinite(value) and torch.isfinite(logp).all()):
            raise RuntimeError("Non-finite behavior score")
        row["old_logp"] = logp.detach().cpu()
        row["value"] = float(value.detach())
        del value, logp
        # With one move, the terminal reward is the return and GAE is reward minus value.
        row["advantage"] = row["terminal"] - row["value"]

    passes = []
    actor_only_grad = None
    for epoch in range(PASSES):
        opt.zero_grad(set_to_none=True)
        actor_total = value_total = replay_error = 0.0
        clipped_tokens = 0
        for row in rows:
            value, logp = predict(model, critic, row["prompt_ids"], row["action_ids"])
            old = row["old_logp"].to(logp.device)
            actor, clipped = policy_loss(logp, old, row["advantage"])
            value_loss = (value - row["terminal"]).square()
            loss = (actor + 0.5 * value_loss) / len(rows)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite PPO loss")
            if epoch == 0 and logp.numel():
                replay_error = max(replay_error, float((logp.detach() - old).abs().max()))
                if actor_only_grad is None:
                    gradients = torch.autograd.grad(actor, tuple(projections.values()), retain_graph=True)
                    actor_only_grad = grad_norm(gradients)
                    del gradients
            loss.backward()
            actor_total += float(actor.detach()) / len(rows)
            value_total += float(value_loss.detach()) / len(rows)
            clipped_tokens += clipped
        if epoch == 0 and replay_error > 0.002:
            raise RuntimeError(f"Behavior score replay differed by {replay_error:.6g}")
        if epoch == 0 and (not actor_only_grad or not math.isfinite(actor_only_grad)):
            raise RuntimeError(f"Invalid policy-only gradient norm: {actor_only_grad}")
        actor_norm = grad_norm([param.grad for param in projections.values()])
        critic_norm = grad_norm([param.grad for param in critic.parameters()])
        torch.nn.utils.clip_grad_norm_([*projections.values(), *critic.parameters()], 1.0,
                                      error_if_nonfinite=True)
        opt.step()
        metrics = dict(pass_number=epoch + 1, policy_loss=actor_total, value_loss=value_total,
                       actor_gradient_norm=actor_norm, critic_gradient_norm=critic_norm,
                       clipped_tokens=clipped_tokens)
        if epoch == 0:
            metrics["max_behavior_replay_error"] = replay_error
        passes.append(metrics)
        print(json.dumps(dict(event="optimizer_pass", **metrics)), flush=True)

    weights = snapshot(projections)
    value_head = snapshot(dict(critic.named_parameters()))
    actor_delta = max(float((weights[k] - start_policy[k]).abs().max()) for k in weights)
    critic_delta = max(float((value_head[k] - start_critic[k]).abs().max()) for k in value_head)
    if not all(math.isfinite(delta) and delta > 0 for delta in (actor_delta, critic_delta)):
        raise RuntimeError("PPO did not change both policy and critic weights")

    state = opt.state_dict()
    for slot in state["state"].values():
        for key, value in slot.items():
            slot[key] = value.cpu()
    temp = args.output / "checkpoint.tmp"
    checkpoint = args.output / "checkpoint.pt"
    torch.save(dict(policy=weights, critic=value_head, optimizer=state), temp)
    temp.replace(checkpoint)
    print(json.dumps(dict(event="checkpoint_saved", bytes=checkpoint.stat().st_size)), flush=True)
    probes = [row for row in rows if row["action_ids"]][:4]
    with torch.no_grad():
        expected = [tuple(t.cpu() for t in predict(model, critic, r["prompt_ids"], r["action_ids"]))
                    for r in probes]
    del opt, model, critic, projections
    release_cuda()

    restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, projections = load_replayable_policy(base, restored["policy"])
    critic = torch.nn.Linear(hidden_size, 1, device="cuda")
    critic.load_state_dict(restored["critic"])
    opt = optimizer_for(projections, critic)
    opt.load_state_dict(restored["optimizer"])
    assert all(torch.equal(param.detach().cpu(), weights[k]) for k, param in projections.items())
    assert all(torch.equal(param.detach().cpu(), value_head[k]) for k, param in critic.named_parameters())
    loaded_slots = opt.state_dict()["state"]
    assert len(loaded_slots) == len(state["state"]) == len(weights) + len(value_head)
    assert all(torch.equal(loaded_slots[i][key].cpu(), tensor)
               for i, slot in state["state"].items() for key, tensor in slot.items())
    with torch.no_grad():
        for row, before in zip(probes, expected):
            after = predict(model, critic, row["prompt_ids"], row["action_ids"])
            for actual, wanted in zip(after, before):
                torch.testing.assert_close(actual.cpu(), wanted, atol=0.002, rtol=0)

    with (args.output / "attempts.jsonl").open("x") as output:
        for group in groups:
            for slot, row in enumerate(group, 1):
                record = {key: value for key, value in row.items()
                          if key not in {"prompt_ids", "action_ids", "old_logp"}}
                output.write(json.dumps(dict(slot=slot, action_tokens=len(row["action_ids"]), **record),
                                        ensure_ascii=False) + "\n")
    result = dict(states=len(cases), attempts=len(rows), mixed_reward_states=mixed,
                  all_failure_states=failed, verified_proofs=int(sum(row["terminal"] for row in rows)),
                  action_outcomes=Counter(row["record"]["lean_result"] for row in rows),
                  policy_only_gradient_norm=actor_only_grad, policy_max_abs_delta=actor_delta,
                  critic_max_abs_delta=critic_delta, pad_and_eos_checks="passed", optimizer_passes=passes,
                  checkpoint_reload="passed", reload_probes=len(probes), optimizer_slots=len(loaded_slots),
                  linear_attention="Transformers PyTorch reference kernels",
                  checkpoint_sha256=digest(checkpoint),
                  peak_cuda_gib=round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                  seconds=round(monotonic() - start, 1))
    save(args.output / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
