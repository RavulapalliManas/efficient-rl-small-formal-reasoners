#!/usr/bin/env python3
"""Two on-policy reward arms on verified TRAIN prefixes, with one new move per try."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import re

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, StopStringCriteria, StoppingCriteria

from teacher_audit import Lean, Teacher, digest, feedback_record, teacher_bonus, verified_cases

ARMS = ("terminal", "teacher")
ROUNDS = 3
GROUPS_PER_ROUND = 8
TRIES = 4
MAX_TOKENS = 128
SEED = 2404
LEARNING_RATE = 3e-5
FENCE = chr(96) * 3


class ClosingFence(StoppingCriteria):
    def __init__(self, criterion, width):
        self.criterion = criterion
        self.width = width
        self.opened = None
        self.closed_at = None

    def __call__(self, ids, scores, **kwargs):
        hit = self.criterion(ids[:, self.width:], scores)
        if self.opened is None:
            self.opened = torch.zeros_like(hit, dtype=torch.bool)
            self.closed_at = torch.zeros_like(hit, dtype=torch.long)
        closed = self.opened & hit
        self.closed_at = torch.where(closed & (self.closed_at == 0), ids.shape[-1] - self.width, self.closed_at)
        self.opened |= hit
        return closed


def release_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def load_student(base, previous):
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
    model.requires_grad_(False)
    selected = {}
    for i in range(model.config.num_hidden_layers - 2, model.config.num_hidden_layers):
        attention = model.model.layers[i].self_attn
        for layer in ("q_proj", "v_proj"):
            module = getattr(attention, layer).float().requires_grad_(True)
            selected.update({f"model.layers.{i}.self_attn.{layer}.{key}": value
                             for key, value in module.named_parameters()})
    if previous is not None:
        model.load_state_dict(previous, strict=False)
    model.to("cuda").eval()
    # Read the live parameter objects after moving to the GPU.
    return model, {name: model.get_parameter(name) for name in selected}


def whole_proof(check, case, action):
    from bench_lean_verifier import axiom_report, one_command_check

    name = re.match(r"theorem (train_\w+)\b", case["header"])[1]
    body = "\n".join("  " + line for move in [*case["prefix"], action]
                     for line in check.wrap(move).splitlines())
    decl = "nonrec " + case["header"] + " := by\n" + body + "\n"
    command = one_command_check(decl) + decl + f"#print axioms {name}\n"
    reply = check.send({"cmd": command, "env": check.env})
    axioms = axiom_report(reply, command.count("\n"), name)
    if check.code(reply)[0] or reply.get("sorries") or axioms is None:
        return False
    return set(axioms) <= {"propext", "Classical.choice", "Quot.sound"}


def sample_groups(model, tokenizer, lean, check, cases, seed):
    from rl_components.actions import parse_action
    from rl_components.environment import forbidden

    criterion = StopStringCriteria(tokenizer, [FENCE])
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.pad_token_id}
    groups = []
    for index, case in enumerate(cases):
        state, history = lean.restore(case)
        ids = tokenizer.apply_chat_template([{"role": "user", "content": case["prompt"]}],
                                            tokenize=True, add_generation_prompt=True)
        if len(ids) > 2048:
            raise RuntimeError(f"TRAIN prompt over budget: {case['problem_id']}")
        batch = torch.tensor([ids] * TRIES, device="cuda")
        torch.manual_seed(seed + index)
        stopper = ClosingFence(criterion, len(ids))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.generate(input_ids=batch, attention_mask=torch.ones_like(batch),
                                    do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
                                    max_new_tokens=MAX_TOKENS, pad_token_id=tokenizer.pad_token_id,
                                    stopping_criteria=[stopper])
        group = []
        for generated, closed in zip(output[:, len(ids):].tolist(), stopper.closed_at.tolist()):
            if closed:
                generated = generated[:closed]
            end = next((i + 1 for i, token in enumerate(generated) if token in stop_ids), len(generated))
            action_ids = generated[:end]
            text = tokenizer.decode(action_ids, skip_special_tokens=True).strip()
            parsed = parse_action(text, 1).get("tactics")
            action = parsed[0] if parsed else text
            if not parsed:
                result = "format_error", None, "Could not parse a single Lean move"
            elif forbidden(text) or forbidden(action):
                result = "forbidden", None, "Forbidden Lean construct"
            else:
                result = lean.inspect(case, state, history, action)
            if result[0] == "closed":
                if whole_proof(check, case, action):
                    result = "accepted", [], None
                else:
                    result = "replay_rejected", [], "Independent Lean check rejected the assembled proof"
            group.append(dict(problem_id=case["problem_id"], step=case["step"], proof_id=case["proof_id"],
                              prompt_ids=ids, action_ids=action_ids, generated=text,
                              record=feedback_record(case, action, result),
                              terminal=float(result[0] == "accepted"), bonus=0.0))
        groups.append(group)
    return groups


def train(model, params, groups, arm, state):
    from rl_components.objectives import LeaveOneOutObjective, action_logprob

    optimizer = torch.optim.AdamW(params.values(), lr=LEARNING_RATE, weight_decay=0.0)
    if state is not None:
        optimizer.load_state_dict(state)
    optimizer.zero_grad(set_to_none=True)
    objective = LeaveOneOutObjective()
    informative = 0
    loss_value = 0.0
    for group in groups:
        rewards = [row["terminal"] + row["bonus"] for row in group]
        advantages = [item[0] for item in objective.advantages([[r] for r in rewards])]
        informative += len(set(rewards)) > 1
        for row, advantage in zip(group, advantages):
            row["reward"] = row["terminal"] + row["bonus"]
            row["advantage"] = advantage
            if not advantage:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logp = action_logprob(model, row["prompt_ids"], row["action_ids"], torch)
                loss = -advantage * logp / (len(groups) * TRIES)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss for {arm}")
            loss.backward()
            loss_value += float(loss.detach())
    norm = 0.0
    if informative:
        norm = float(torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True))
        optimizer.step()
    saved = {name: value.detach().cpu() for name, value in params.items()}
    state = optimizer.state_dict()
    for slot in state["state"].values():
        for key, tensor in slot.items():
            slot[key] = tensor.cpu()
    return saved, state, dict(informative_groups=informative, loss=loss_value, gradient_norm=norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("project", "audit", "output", "export"):
        parser.add_argument("--" + path, type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    if (audit.get("code_sha256") != digest(Path(__file__).with_name("teacher_audit.py"))
            or audit.get("records") != 32 or audit.get("valid_json", 0) < 27
            or audit.get("changed_bonused", 0) < 2
            or any(audit.get(key, 0) for key in ("rejected_bonused", "unchanged_or_repeated_bonused",
                                                 "irrelevant_control_bonused"))):
        raise RuntimeError("Teacher audit gate failed; review the saved labels before awarding rewards")
    args.output.mkdir()
    base = args.project / "full-train/student/final"
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    cases = list(verified_cases(args.project, "sft_train.jsonl", ROUNDS * GROUPS_PER_ROUND))
    receipt = dict(base=str(base), base_weights_sha256=digest(base / "model.safetensors"),
                   audit=audit, rounds=ROUNDS, groups_per_round=GROUPS_PER_ROUND, tries=TRIES,
                   max_tokens=MAX_TOKENS, seed=SEED, learning_rate=LEARNING_RATE,
                   train_trace_sha256=json.loads((args.project / "full-train/data/manifest.json").read_text())
                   ["training_files"]["sft_train.jsonl"],
                   cases=[{key: row[key] for key in ("problem_id", "step", "proof_id")} for row in cases])
    (args.output / "inputs.json").write_text(json.dumps(receipt, indent=2) + "\n")
    lean = Lean(args.project, args.output)
    weights, optimizer = {arm: None for arm in ARMS}, {arm: None for arm in ARMS}
    try:
        check = Lean(args.project, args.output)
        try:
            with (args.output / "metrics.jsonl").open("x") as metrics, (args.output / "moves.jsonl").open("x") as raw:
                for round_index in range(ROUNDS):
                    start = round_index * GROUPS_PER_ROUND
                    chunk = cases[start:start + GROUPS_PER_ROUND]
                    groups = {}
                    for arm in ARMS:
                        model, _ = load_student(base, weights[arm])
                        groups[arm] = sample_groups(model, tokenizer, lean, check, chunk, SEED + start)
                        del model, _
                        release_cuda()
                    changed = [row for group in groups["teacher"] for row in group
                               if row["record"]["lean_result"] == "changed"]
                    if changed:
                        teacher = Teacher(args.project)
                        judgments = {}
                        for row in changed:
                            key = row["problem_id"], row["record"]["action"]
                            if key not in judgments:
                                judgments[key] = teacher.judge(row["record"])
                            row["teacher"] = judgments[key]
                            row["bonus"] = teacher_bonus(row["record"], row["teacher"]["judgment"])
                        del teacher
                        release_cuda()
                    for arm in ARMS:
                        model, params = load_student(base, weights[arm])
                        weights[arm], optimizer[arm], results = train(model, params, groups[arm], arm, optimizer[arm])
                        save_file(weights[arm], args.output / f"{arm}-round-{round_index + 1}.safetensors")
                        del model, params
                        release_cuda()
                        rows = [row for group in groups[arm] for row in group]
                        for row in rows:
                            row.pop("prompt_ids")
                            raw.write(json.dumps(dict(round=round_index + 1, arm=arm, **row), ensure_ascii=False) + "\n")
                        raw.flush()
                        status = Counter(row["record"]["lean_result"] for row in rows)
                        report = dict(round=round_index + 1, arm=arm, outcomes=dict(status),
                                      trials=len(rows), teacher_positive=sum(bool(r["bonus"]) for r in rows),
                                      mean_reward=sum(r["reward"] for r in rows) / len(rows), **results)
                        metrics.write(json.dumps(report) + "\n")
                        metrics.flush()
                        print(json.dumps(report), flush=True)
        finally:
            check.close(check.repl)
    finally:
        lean.close(lean.repl)
    for arm in ARMS:
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
        model.load_state_dict(weights[arm], strict=False)
        model.save_pretrained(args.export / arm)
        tokenizer.save_pretrained(args.export / arm)
        del model


if __name__ == "__main__":
    main()
