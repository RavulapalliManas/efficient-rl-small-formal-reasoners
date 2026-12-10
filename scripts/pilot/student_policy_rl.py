"""Update the student from fresh Lean-verified samples with matched reward arms."""

import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from transformers import GenerationConfig, TopPLogitsWarper

from collect_progress import complete_body, decision
from grader_pilot import (ACTOR, Generator, completed_reasoning_context, problem_prompt, read_rows, split_thought,
                          stable_problems, verified_candidate, write_row)
from reward_viability import FENCE
import verify
from whole_proof_sft import digest_file, save


LEAN_RUNTIME_FAILURES = {"setup_error", "crash"}


def leave_one_out(rewards):
    if len(rewards) < 2:
        raise ValueError("Reward baselines require at least two independent samples")
    total = sum(rewards)
    return [reward - (total - reward) / (len(rewards) - 1) for reward in rewards]


class TracedSampler:
    """Retain the sampled distribution's actual support for exact token credit."""

    def __init__(self, config, first_token_exclusions=(), *, record_supports=True):
        self.temperature = config["temperature"]
        self.top_k = config["top_k"]
        self.top_p = TopPLogitsWarper(config["top_p"])
        self.steps = []
        self.step_count = 0
        self.record_supports = record_supports
        self.first_token_exclusions = list(first_token_exclusions)

    def __call__(self, input_ids, scores):
        scaled = scores.float() / self.temperature
        if self.step_count == 0 and self.first_token_exclusions:
            scaled[:, self.first_token_exclusions] = -torch.inf
        logits, ids = scaled.topk(self.top_k, dim=-1)
        logits = self.top_p(input_ids, logits)
        if self.record_supports:
            allowed = torch.isfinite(logits[0])
            self.steps.append({"ids": ids[0, allowed].tolist(), "logits": logits[0, allowed].tolist()})
        self.step_count += 1
        return torch.full_like(scores, -torch.inf).scatter(1, ids, logits.to(scores.dtype))


def sample_segment(actor, prefix, stops, limit, seed, config, first_token_exclusions=(), *, record_supports=True):
    torch.manual_seed(seed)
    sampler = TracedSampler(config, first_token_exclusions, record_supports=record_supports)
    settings = GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=limit,
                                eos_token_id=stops, pad_token_id=actor.tokenizer.pad_token_id, use_cache=True)
    inputs = torch.tensor([prefix], dtype=torch.long, device="cuda")
    cache = {"past_key_values": actor.recurrent_cache()} if hasattr(actor, "recurrent_cache") else {}
    with torch.inference_mode():
        generated = actor.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                         generation_config=settings, logits_processor=[sampler], **cache)
    tail = generated[0, len(prefix):].tolist()
    if len(tail) != sampler.step_count or not tail:
        raise ValueError("Generation and recorded sampling distributions disagree")
    if record_supports:
        for token, record in zip(tail, sampler.steps, strict=True):
            if token not in record["ids"]:
                raise ValueError("A sampled token is outside the recorded support")
    return tail, sampler.steps


def episode(actor, verifier, case, seed, config, prompt=None, *, record_supports=True):
    started = time.monotonic()
    tokenizer = actor.tokenizer
    if prompt is None:
        prompt = problem_prompt(case["statement"])
    messages = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    delimiter = tokenizer.encode("</think>", add_special_tokens=False)
    if len(delimiter) != 1:
        raise ValueError("Expected a single tokenizer reasoning delimiter")
    eos = actor._eos_ids()
    thought, thinking_steps = sample_segment(actor, prompt_ids, delimiter + eos, config["reasoning_tokens"] - 1,
                                            seed, config, record_supports=record_supports)
    context = prompt_ids + thought
    positions = list(range(len(prompt_ids), len(context)))
    forced = []
    prefix, tail, proof_steps = [], [], []
    if thought[-1] not in eos and thought[-1:] != delimiter:
        forced.append(len(context))
        context += delimiter
    body = ""
    if context[-1:] == delimiter:
        prefix_text = FENCE + case["prefix"]
        prefix = tokenizer.encode(prefix_text, add_special_tokens=False)
        tail, proof_steps = sample_segment(actor, context + prefix, eos, config["suffix_tokens"], seed + 1, config,
                                           first_token_exclusions=config.get("first_proof_token_exclusions", ()),
                                           record_supports=record_supports)
        surface = tokenizer.decode(prefix + (tail[:-1] if tail[-1] in eos else tail), skip_special_tokens=False)
        if not surface.startswith(prefix_text):
            raise ValueError("A sampled proof changed the frozen Lean prefix")
        body = complete_body("</think>" + surface)
    else:
        surface = ""
    start = len(context) + len(prefix)
    positions += list(range(start, start + len(tail)))
    proof_cap_hit = bool(tail and len(tail) == config["suffix_tokens"] and tail[-1] not in eos)
    generation_seconds = time.monotonic() - started
    verdict = verified_candidate(verifier, case["statement"], body)
    return {"id": case["id"], "group": case["group"], "statement": case["statement"], "seed": seed,
            "prompt": prompt, "context_ids": context, "sequence": context + prefix + tail,
            "sampled_positions": positions, "supports": thinking_steps + proof_steps, "forced_closure_positions": forced,
            "thought_sampled": len(thought), "proof_cap_hit": proof_cap_hit, "verdict": verdict, "body": body,
            "generation_seconds": generation_seconds,
            "generation": {"text": "</think>" + surface, "prefix_token_ids": prefix,
                           "suffix_token_ids": tail, "seed": seed + 1}}


def replay_logprobs(model, sample, config):
    positions = torch.tensor(sample["sampled_positions"], dtype=torch.long, device="cuda")
    ids = torch.tensor([sample["sequence"]], dtype=torch.long, device="cuda")
    logits = model(input_ids=ids, logits_to_keep=positions - 1, use_cache=False).logits[0]
    targets = ids[0, positions]
    vocabulary, old, mask = [], [], []
    width = config["top_k"]
    for item in sample["supports"]:
        padding = width - len(item["ids"])
        vocabulary.append(item["ids"] + [0] * padding)
        old.append(item["logits"] + [0.0] * padding)
        mask.append([True] * len(item["ids"]) + [False] * padding)
    index = torch.tensor(vocabulary, dtype=torch.long, device=ids.device)
    valid = torch.tensor(mask, dtype=torch.bool, device=ids.device)
    previous = torch.as_tensor(old, dtype=torch.float32, device=ids.device)
    new = logits.gather(1, index).float() / config["temperature"]
    chosen = (index == targets.unsqueeze(1)) & valid
    if not torch.all(chosen.sum(dim=1) == 1).item():
        raise ValueError("A target position has an ambiguous sampling distribution")
    columns = chosen.to(torch.long).argmax(dim=1, keepdim=True)
    new_logprobs = new.masked_fill(~valid, -torch.inf).log_softmax(dim=1).gather(1, columns).flatten()
    old_logprobs = previous.masked_fill(~valid, -torch.inf).log_softmax(dim=1).gather(1, columns).flatten()
    drift = (new_logprobs.detach() - old_logprobs).abs()
    return new_logprobs, {"mean": drift.mean().item(), "max": drift.max().item()}


def valid_replay(drift, config):
    return (drift["mean"] <= config["mean_replay_tolerance"]
            and drift["max"] <= config.get("max_replay_tolerance", float("inf")))


def check_sampler(actor, verifier, config):
    trace = TracedSampler({**config, "top_p": 1.0, "top_k": 2})
    scores = torch.tensor([[1.0, 3.0, 2.0]], device="cuda")
    processed = trace(torch.zeros(1, 1, dtype=torch.long, device="cuda"), scores)
    if trace.steps[0]["ids"] != [1, 2] or torch.isfinite(processed).sum().item() != 2:
        raise ValueError("Sampling-support fixture failed")
    if leave_one_out([1.0, 0.0, 0.0]) != [1.0, -0.5, -0.5]:
        raise ValueError("Leave-one-out fixture failed")
    case = {"id": "preflight", "group": "preflight", "statement": "(n : ℕ) : n = n", "prefix": ""}
    if verifier.check(case["statement"], "  rfl")["status"] != "accepted":
        raise ValueError("The known accepted proof did not replay")
    sample = episode(actor, verifier, case, config["seed"] - 2,
                     {**config, "reasoning_tokens": 16, "suffix_tokens": 16})
    actor.model.train()
    try:
        with torch.no_grad():
            _, drift = replay_logprobs(actor.model, sample, config)
    finally:
        actor.model.eval()
    if not valid_replay(drift, config):
        raise ValueError(f"Policy replay differs from cached generation on the short fixture: {drift}")
    return {"behavior_replay_logprob_difference": drift, "sampled_tokens": len(sample["sampled_positions"])}


class CompletionHead:
    def __init__(self, root, actor_config, groups, config):
        run = root / config["head_run"]
        summary = json.loads((run / "summary.json").read_text())
        fit = json.loads((run / "run-config.json").read_text())
        if not summary["fit"]:
            raise ValueError("The completion-head fit has no usable result")
        if fit["actor"]["adapter_sha256"] != actor_config["adapter_sha256"]:
            raise ValueError("The completion head uses a different SFT feature model")
        trained = summary["train_groups"]
        if set(trained).intersection(groups):
            raise ValueError("Policy episodes overlap completion-head training groups")
        scores = summary["state_scores"]
        if (summary["groups_with_paired_models"] < config["minimum_value_groups"]
                or scores["hidden_brier"] >= min(scores["constant_brier"], scores["action_length_brier"])):
            raise ValueError("The frozen head has not passed the exploratory grouped prediction gate")
        weights = torch.load(run / "completion-head.pt", map_location="cuda", weights_only=True)
        self.weight, self.bias = weights["weight"].float(), weights["bias"].float()
        self.actor = Generator(ACTOR, actor_config["actor_revision"], adapter=root / "sft-20261203-a/adapter")

    def estimate(self, sample, prefix_ids, verifier):
        tokens = sample["context_ids"] + prefix_ids
        with torch.inference_mode():
            inputs = torch.tensor([tokens], dtype=torch.long, device="cuda")
            result = self.actor.model(input_ids=inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1)
            vector = F.normalize(result.hidden_states[-1][0, -1].float(), dim=0)
            return F.linear(vector, self.weight, self.bias).sigmoid().item()


class MeasuredProgress:
    def __init__(self, actor, config, output, student_tokenizer=None):
        self.actor = actor
        self.student_tokenizer = student_tokenizer
        self.seeds = config["lookahead_seeds"]
        self.budget = config["lookahead_tokens"]
        self.output = output
        self.values = {}
        self.rollouts = 0
        self.generation_seconds = 0.0

    def estimate(self, sample, prefix_ids, verifier):
        context = sample["context_ids"]
        key = (sample["id"], tuple(context), tuple(prefix_ids))
        if key in self.values:
            return self.values[key]
        value_prefix_ids = prefix_ids
        tokenizer = self.student_tokenizer or self.actor.tokenizer
        prefix = tokenizer.decode(prefix_ids, skip_special_tokens=False)
        if self.student_tokenizer is not None:
            thought_length = sample["thought_sampled"] + len(sample["forced_closure_positions"])
            thought_tokens = context[-thought_length:]
            thought, _ = split_thought(tokenizer.decode(thought_tokens, skip_special_tokens=False))
            context = completed_reasoning_context(self.actor.tokenizer, sample["prompt"], thought)
            value_prefix_ids = self.actor.tokenizer.encode(prefix, add_special_tokens=False)
        verdicts = []
        for seed in self.seeds:
            roll, = self.actor.generate_lean_suffixes(context, [prefix], self.budget, seed,
                                                       proof_prefix_token_ids=[value_prefix_ids])
            if not roll["text"].startswith("</think>" + prefix):
                raise ValueError("A value rollout changed its frozen proof decision")
            result = verified_candidate(verifier, sample["statement"], complete_body(roll["text"]))
            verdicts.append(result["status"])
            self.rollouts += 1
            self.generation_seconds += roll["batch_gpu_seconds"]
            trace = {"id": sample["id"], "group": sample["group"], "policy_seed": sample["seed"],
                     "context_ids": context, "generation": roll, "verdict": result}
            if self.student_tokenizer is not None:
                trace.update(student_context_ids=sample["context_ids"], student_prefix_ids=prefix_ids, student_prefix=prefix)
            write_row(self.output, trace)
        value = (None if any(status in LEAN_RUNTIME_FAILURES for status in verdicts)
                 else verdicts.count("accepted") / len(verdicts))
        self.values[key] = value
        return value


def step_rewards(samples, mode, actor, verifier, head, config):
    branches = []
    for sample in samples:
        item = None
        if mode != "terminal" and sample["generation"]["suffix_token_ids"]:
            item = decision(actor.tokenizer, sample, config["decision_tokens"], include_headings=head is not None)
        if not item:
            branches.append({"score": 0.0, "tokens": 0})
            continue
        prefix = complete_body("</think>" + item["text"])
        finished = verifier.check(sample["statement"], prefix)
        if finished["status"] in LEAN_RUNTIME_FAILURES:
            branches.append({"score": 0.0, "tokens": 0, "check": finished})
            continue
        if mode == "lean_local":
            # This deliberately tests executability as a local reward.
            state = verifier.state(sample["statement"], prefix) if finished["status"] != "accepted" else finished
            if state["status"] in {"accepted", "state"}:
                value = 1.0
            elif finished["status"] == "forbidden_construct" or finished.get("first_error_body_line") is not None:
                value = -1.0
            else:
                branches.append({"score": 0.0, "tokens": 0, "check": state})
                continue
        else:
            before = head.estimate(sample, sample["generation"]["prefix_token_ids"], verifier)
            after = (1.0 if finished["status"] == "accepted"
                     else head.estimate(sample, item["prefix_ids"], verifier))
            if before is None or after is None:
                branches.append({"score": 0.0, "tokens": 0, "choice": item, "before_value": before, "after_value": after})
                continue
            value = max(-config["value_clip"], min(config["value_clip"], after - before))
            branches.append({"score": value, "tokens": len(item["action_token_ids"]), "choice": item,
                             "before_value": before, "after_value": after})
            continue
        branches.append({"score": value, "tokens": len(item["action_token_ids"]), "choice": item})
    return branches


def balanced_terminal_scale(advantages, lengths, token_budget):
    total_advantage = sum(abs(advantage) for advantage in advantages)
    if total_advantage == 0:
        return 0.0
    token_mass = sum(abs(advantage) * length for advantage, length in zip(advantages, lengths, strict=True))
    return token_mass / (token_budget * total_advantage)


def terminal_outcomes(samples, *, censor_unresolved):
    if len(samples) < 2:
        raise ValueError("Reward baselines require at least two independent samples")
    labels, reasons = [], []
    for sample in samples:
        status = sample["verdict"]["status"]
        reason = None
        if status == "accepted":
            label = 1.0
        elif not censor_unresolved:
            label = 0.0
        elif status == "timeout":
            label, reason = None, "verifier_timeout"
        elif sample["proof_cap_hit"]:
            label, reason = None, "proof_token_cap"
        elif sample["forced_closure_positions"]:
            label, reason = None, "reasoning_token_cap"
        elif status in {"rejected", "forbidden_construct"}:
            label = 0.0
        else:
            label, reason = None, status
        labels.append(label)
        reasons.append(reason)
    known = [(index, label) for index, label in enumerate(labels) if label is not None]
    centered = [0.0] * len(labels)
    if len(known) > 1:
        for (index, _), value in zip(known, leave_one_out([label for _, label in known]), strict=True):
            centered[index] = value
    return centered, labels, reasons


def update(actor, optimizer, samples, branches, config, terminal_weighting="token_sum"):
    if any(row["verdict"]["status"] in LEAN_RUNTIME_FAILURES for row in samples):
        return {"state": "verifier_runtime_failure", "samples": []}
    censor = config.get("censor_unresolved_terminal", False)
    terminal, labels, reasons = terminal_outcomes(samples, censor_unresolved=censor)
    token_budget = config["reasoning_tokens"] + config["suffix_tokens"]
    terminal_scale = (balanced_terminal_scale(terminal, [len(row["sampled_positions"]) for row in samples], token_budget)
                      if terminal_weighting == "attempt_mean" else None)
    eligible = [(index, row["score"]) for index, row in enumerate(branches) if row["tokens"]]
    local = [0.0] * len(branches)
    if len(eligible) > 1:
        for (index, _), credit in zip(eligible, leave_one_out([value for _, value in eligible]), strict=True):
            local[index] = credit
    optimizer.zero_grad(set_to_none=True)
    evidence = []
    for sample, branch, terminal_credit, local_credit, label, reason in zip(samples, branches, terminal, local, labels, reasons, strict=True):
        local_credit = local_credit if branch["tokens"] else 0.0
        row = {"terminal_advantage": terminal_credit, "process_advantage": local_credit}
        if censor:
            row.update(terminal_outcome=label, unresolved_terminal_reason=reason)
        evidence.append(row)
        if not terminal_credit and not local_credit:
            continue
        logprobs, drift = replay_logprobs(actor.model, sample, config)
        row["behavior_replay_logprob_difference"] = drift
        if not torch.isfinite(logprobs).all() or not valid_replay(drift, config):
            optimizer.zero_grad(set_to_none=True)
            return {"state": "replay_disagreement", "samples": evidence}
        if terminal_scale is None:
            loss = -terminal_credit * logprobs.sum() / token_budget
            row["terminal_coefficient_mass"] = abs(terminal_credit) * logprobs.numel() / token_budget
        else:
            loss = -terminal_credit * terminal_scale * logprobs.mean()
            row["terminal_coefficient_mass"] = abs(terminal_credit) * terminal_scale
        if local_credit:
            offset = sample["thought_sampled"]
            action = logprobs[offset:offset + branch["tokens"]]
            loss = loss - config["process_weight"] * local_credit * action.mean()
        (loss / len(samples)).backward()
        row["loss"] = loss.item()
    changed = any("loss" in row for row in evidence)
    if not changed:
        return {"state": "no_contrast", "samples": evidence}
    params = [param for param in actor.model.parameters() if param.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(params, config["grad_norm_clip"])
    if not torch.isfinite(norm):
        raise RuntimeError("Nonfinite policy gradient")
    if norm.item() == 0:
        return {"state": "zero_gradient", "samples": evidence}
    optimizer.step()
    return {"state": "updated", "samples": evidence, "grad_norm": norm.item()}


def evaluate(root, mode, binding, adapter, holdout, config, load_actor):
    run = root / f"dev-{binding.get('model_family', 'qwen')}-rl-{mode}-20261203-a"
    run.mkdir()
    _, dev = stable_problems(root)
    save(run / "run-config.json", {"config": config, "actor": binding, "mode": mode,
         "adapter_sha256": digest_file(adapter / "adapter_model.safetensors"),
         "train_holdout": [case["id"] for case in holdout], "slurm_job": os.environ["SLURM_JOB_ID"]})
    actor = load_actor(adapter)
    outcomes = {}
    try:
        with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            full_dev = [{**dev[item], "prefix": ""} for item in config["dev_ids"]]
            for scope, cases, seeds, budget in (
                ("train_holdout_anchor", holdout, config["holdout_seeds"], config["suffix_tokens"]),
                ("whole_dev", full_dev, [config["dev_seed"]], config["dev_proof_tokens"]),
            ):
                accepted = 0
                for case in cases:
                    for seed in seeds:
                        sample = episode(actor, verifier, case, seed, {**config, "suffix_tokens": budget})
                        sample.pop("supports")
                        accepted += sample["verdict"]["status"] == "accepted"
                        write_row(run / "outcomes.jsonl", {**sample, "scope": scope, "suffix_budget": budget})
                        print(scope, case["id"], seed, sample["verdict"]["status"], flush=True)
                outcomes[scope] = {"accepted": accepted, "attempts": len(cases) * len(seeds)}
    finally:
        actor.close()
    save(run / "summary.json", outcomes)
    print(json.dumps(outcomes), flush=True)


def ouro_policy(root, protocol, initial, qwen_sft=None):
    from transformers import AutoTokenizer

    from ouro_dev import OuroGenerator, checkpoint

    source, weights = checkpoint(root)
    sft_run = initial.parent
    fit = json.loads((sft_run / "sft-summary.json").read_text())
    prepared = json.loads((sft_run / "sft-input-receipt.json").read_text())
    qwen_sft = qwen_sft or root / "sft-20261203-a"
    qwen_receipt = json.loads((qwen_sft / "sft-input-receipt.json").read_text())
    if (fit["revision"] != weights["revision"] or fit["rows"] != qwen_receipt["selected_groups"]
            or fit["sft_input_sha256"] != prepared["sha256"]
            or prepared["qwen_rows_sha256"] != qwen_receipt["sha256"]):
        raise ValueError("The Ouro adapter does not bind to the matched Qwen SFT proof cohort")
    if digest_file(sft_run / "sft-train.jsonl") != prepared["sha256"]:
        raise ValueError("The Ouro SFT rows changed after fitting")
    depth = protocol["ouro_sft"]["depth"]
    sft_config = json.loads((sft_run / "run-config.json").read_text())
    if sft_config["protocol"]["depth"] != depth or sft_config["dtype"] != "float32":
        raise ValueError("The Ouro SFT depth or precision differs from the policy configuration")
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "left"
    binding = {"model_family": "ouro", "actor_revision": weights["revision"], "depth": depth,
               "dtype": "float32", "sft_input_sha256": prepared["sha256"],
               "adapter_sha256": digest_file(initial / "adapter_model.safetensors")}

    def load_actor(adapter, trainable=False):
        return OuroGenerator(source, tokenizer, depth, adapter=adapter, trainable_adapter=trainable)

    return binding, load_actor


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen", "ouro"), default="qwen")
    parser.add_argument("--reward", choices=("sft", "terminal", "lean_local", "lean_progress", "measured_progress", "teacher_progress"),
                        required=True)
    parser.add_argument("--terminal-weighting", choices=("token_sum", "attempt_mean"), default="token_sum")
    parser.add_argument("--censor-unresolved-terminal", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.reward == "sft" and not args.evaluate:
        parser.error("Use --evaluate for the unchanged SFT arm")
    if args.model == "ouro" and args.reward in ("lean_progress", "measured_progress", "teacher_progress"):
        parser.error("This progress pilot is specific to Qwen")
    if args.terminal_weighting == "attempt_mean" and (args.reward not in ("terminal", "teacher_progress") or args.model != "qwen"):
        parser.error("The attempt-balanced pilot compares Qwen terminal and alternate-prover rewards")
    if args.reward == "teacher_progress" and args.terminal_weighting != "attempt_mean":
        parser.error("Teacher progress must match the attempt-based terminal comparator")
    root = Path.cwd()
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["student_policy_rl"]
    if args.censor_unresolved_terminal:
        config = {**config, "censor_unresolved_terminal": True}
    source = root / config["anchor_run"]
    arm = "terminal_balanced" if args.reward == "terminal" and args.terminal_weighting == "attempt_mean" else args.reward
    if args.censor_unresolved_terminal:
        arm += "_censored"
    run = root / f"train-{args.model}-rl-{arm}-20261203-a"
    if args.model == "ouro":
        initial = root / "ouro-sft-20261203-a/adapter"
        config = {**config, **protocol["ouro_policy_rl"]["replay_gate"]}
        binding, load_actor = ouro_policy(root, protocol, initial)
    else:
        binding = json.loads((source / "run-config.json").read_text())
        initial = root / "sft-20261203-a/adapter"
        if digest_file(initial / "adapter_model.safetensors") != binding["adapter_sha256"]:
            raise ValueError("The initial adapter changed after anchor collection")

        def load_actor(adapter, trainable=False):
            return Generator(ACTOR, binding["actor_revision"], adapter=adapter, trainable_adapter=trainable)
    cases = json.loads((source / "anchor-manifest.json").read_text())["cases"]
    if len(cases) < config["train_groups"] + 2:
        raise ValueError("Not enough anchor cases for the frozen train and holdout split")
    training, heldout = cases[:config["train_groups"]], cases[config["train_groups"]:]
    verify.HEADER += "set_option autoImplicit false\n"
    if args.evaluate:
        adapter = initial if args.reward == "sft" else run / "adapter"
        if args.reward != "sft" and (args.model == "ouro" or args.censor_unresolved_terminal
                or arm in ("terminal_balanced", "measured_progress", "teacher_progress")):
            receipt = json.loads((run / "summary.json").read_text())
            trained = json.loads((run / "run-config.json").read_text())
            if digest_file(adapter / "adapter_model.safetensors") != receipt["adapter_sha256"] or trained["actor"] != binding:
                raise ValueError("Evaluation checkpoint no longer matches the recorded policy update")
        evaluate(root, arm, binding, adapter, heldout, config, load_actor)
        return
    head = (CompletionHead(root, binding, [row["group"] for row in cases], config)
            if args.reward == "lean_progress" else None)
    measured_config = protocol["qwen_measured_progress_rl"] if args.reward == "measured_progress" else None
    teacher_config = None
    if args.reward == "teacher_progress":
        teacher_config = protocol["qwen_teacher_progress_rl"]
        calibration = root / teacher_config["calibration"]
        recount = read_rows(calibration)
        result = recount[0]["teacher_completion"] if len(recount) == 1 else None
        if not result or result["policies"]["teacher_completion"]["correct_on_informative"] < 1:
            raise ValueError("The alternate prover did not distinguish any student-verified branch pair")
        calibration_config = root / teacher_config["calibration_path"] / "run-config.json"
        teacher_revision = json.loads(calibration_config.read_text())["revision"]
        versions = json.loads((root / "model-revisions.json").read_text())
        if teacher_revision != versions[teacher_config["model"]]:
            raise ValueError("The alternate prover differs from the calibrated revision")
        teacher_config = {**teacher_config, "revision": teacher_revision, "calibration_sha256": digest_file(calibration),
                          "calibration_config_sha256": digest_file(calibration_config)}
    if measured_config:
        head = MeasuredProgress(load_actor(initial), measured_config, run / "value-rollouts.jsonl")
    actor = load_actor(initial, trainable=True)
    if teacher_config:
        head = MeasuredProgress(Generator(teacher_config["model"], teacher_config["revision"]), teacher_config,
                                run / "value-rollouts.jsonl", student_tokenizer=actor.tokenizer)
    actor.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in actor.model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("There are no trainable adapter weights")
    initial_params = [p.detach().cpu().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=0.0)
    run.mkdir()
    save(run / "run-config.json", {"config": config, "actor": binding, "reward": args.reward, "terminal_weighting": args.terminal_weighting,
         "measured_progress": measured_config, "teacher_progress": teacher_config,
         "train_ids": [row["id"] for row in training], "holdout_ids": [row["id"] for row in heldout],
         "anchor_manifest_sha256": digest_file(source / "anchor-manifest.json"), "slurm_job": os.environ["SLURM_JOB_ID"]})
    reports = []
    try:
        with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            preflight = check_sampler(actor, verifier, config)
            save(run / "sampling-preflight.json", preflight)
            print(json.dumps({"preflight": preflight}), flush=True)
            for step, case in enumerate(training):
                started = time.monotonic()
                seeds = [config["seed"] + 100 * step + 2 * j for j in range(config["samples_per_group"])]
                episodes = [episode(actor, verifier, case, seed, config) for seed in seeds]
                branches = step_rewards(episodes, args.reward, actor, verifier, head, config)
                for sample, branch in zip(episodes, branches, strict=True):
                    write_row(run / "episodes.jsonl", {**sample, "process": branch})
                actor.model.train()
                try:
                    report = update(actor, optimizer, episodes, branches, config, args.terminal_weighting)
                finally:
                    actor.model.eval()
                report.update(step=step + 1, id=case["id"], accepted=sum(row["verdict"]["status"] == "accepted" for row in episodes),
                              sampled_tokens=sum(len(row["sampled_positions"]) for row in episodes),
                              generation_seconds=sum(row["generation_seconds"] for row in episodes),
                              step_seconds=time.monotonic() - started)
                reports.append(report)
                write_row(run / "updates.jsonl", report)
                print(json.dumps(report), flush=True)
        actor.model.save_pretrained(run / "adapter")
    finally:
        actor.close()
        if head:
            head.actor.close()
    delta = sum((p.detach().cpu() - old_param).square().sum().item()
                for p, old_param in zip(params, initial_params, strict=True)) ** 0.5
    report = {"updated_groups": sum(row["state"] == "updated" for row in reports),
              "attempted_groups": len(reports), "accepted": sum(row["accepted"] for row in reports),
              "episodes": len(reports) * config["samples_per_group"],
              "trainable_parameter_delta_l2": delta,
              "adapter_sha256": digest_file(run / "adapter/adapter_model.safetensors")}
    if measured_config or teacher_config:
        report.update(value_rollouts=head.rollouts, value_generation_seconds=head.generation_seconds)
    save(run / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
