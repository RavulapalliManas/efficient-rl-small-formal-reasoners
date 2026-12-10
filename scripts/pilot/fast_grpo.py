"""Group-relative policy updates on the fast rollout path (vLLM sampler, Lean REPL pool, PEFT trainer on one GPU).

One step: sample K attempts for each of B theorems with the current adapter in vLLM, check them with the Lean pool,
centre each attempt's reward against the other attempts of its theorem (leave-one-out), and take one AdamW step on the
LoRA weights. A theorem whose K attempts all get the same reward has no contrast; it is counted and skipped. The trainer
recomputes log probabilities with the PEFT model and weights each token by the truncated importance ratio
min(exp(trainer - sampler), clip), so a numerical difference between vLLM and the trainer cannot grow the update.
After the step the adapter is saved and vLLM serves the new file under a new LoRA id.

Memory: vLLM takes gpu_memory_utilization of the slice; the trainer holds one bf16 base model, LoRA weights, AdamW
state and the activations of one sequence at a time with gradient checkpointing. Rows are written one at a time.
"""

import argparse
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

from fast_rollout import (RUNTIME_STATUSES, LeanPool, VllmSampler, attempt_seed, check_chunked, duplicate_share,
                          sampled_logprobs)
from grader_pilot import read_rows, write_row
from whole_proof_sft import digest_file, save


LEAN_TIMEOUT = 20  # Seconds per Lean command, as in every earlier screen.
CAP_HIT_VERDICT = {"status": "proof_cap_hit", "first_error": "The proof reached the token cap without a closing fence",
                   "lean_calls": 0, "lean_processes": 0, "wall_seconds": 0.0}


def repeated_lines(body):
    """The EXP-033 audit rule (exp033_audit/failure_modes.py): six or more lines, at most half of them distinct."""
    lines = [line.strip() for line in body.split("\n") if line.strip()]
    return len(lines) >= 6 and len(set(lines)) <= len(lines) / 2


def leave_one_out(rewards):
    if len(rewards) < 2:
        raise ValueError("A group needs at least two attempts")
    total = sum(rewards)
    return [r - (total - r) / (len(rewards) - 1) for r in rewards]


def group_advantages(rows, k):
    """Advantages per attempt, the number of theorems without contrast, and the number of attempts left out because Lean
    failed at runtime. Rows are in groups of k.

    A timeout, crash or setup error that remains after the pool's lone re-check says nothing about the proof (job 2557:
    one body took 20.05 s against a 20 s limit). Scoring it as a wrong proof would push the policy away from a proof that
    may be valid. Such an attempt gets advantage 0, and the other attempts are centred on each other only.
    """
    advantages, flat, runtime = [], 0, 0
    for start in range(0, len(rows), k):
        group = rows[start:start + k]
        if len({r["id"] for r in group}) != 1 or len(group) != k:
            raise ValueError("Attempts are not in complete groups of one theorem")
        valid = [i for i, r in enumerate(group) if r["verdict"]["status"] not in RUNTIME_STATUSES]
        runtime += k - len(valid)
        rewards = [1.0 if group[i]["verdict"]["status"] == "accepted" else 0.0 for i in valid]
        values = [0.0] * k
        if len(valid) < 2 or len(set(rewards)) == 1:
            flat += 1
        else:
            for i, value in zip(valid, leave_one_out(rewards), strict=True):
                values[i] = value
        advantages += values
    return advantages, flat, runtime


def policy_loss(trainer_logprobs, sampler_logprobs, advantage, clip, token_budget):
    """Token-level truncated importance weight times the advantage. The weight carries no gradient."""
    import torch

    weight = (trainer_logprobs.detach() - sampler_logprobs).exp().clamp(max=clip)
    return -(weight * advantage * trainer_logprobs).sum() / token_budget, weight


def trainer_logprobs(model, row, limits):
    """Log probabilities of the sampled tokens with gradient, chunked over positions (fast_rollout.sampled_logprobs)."""
    return sampled_logprobs(model, row, limits, grad=True)


def load_policy(base, adapter):
    import torch
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration

    model = Qwen3_5ForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True).to("cuda")
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def check_no_dropout(model):
    """Gradient checkpointing needs model.train(), and train mode turns on every dropout. Active dropout would make the
    trainer log probabilities random, so the importance weight against the sampler would be wrong."""
    import torch

    active = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Dropout) and module.p > 0]
    config = getattr(model, "config", None)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    if active or getattr(text, "attention_dropout", 0.0):
        raise ValueError(f"Dropout is active in train mode: {active[:5]}")


def check_train_cases(root, cases):
    """Each case must be a frozen V4 TRAIN problem with the same statement and group, and outside every DEV group."""
    from grader_pilot import stable_problems
    from whole_proof_sft import frozen_train

    catalogue = root / "graph-v1/train-catalogue-v4.csv"
    train, _, digest = frozen_train(root, catalogue, catalogue.with_suffix(".sha256").read_text().split()[0])
    dev_groups = {row["group"] for row in stable_problems(root)[1].values()}
    bad = [case["id"] for case in cases if case["id"] not in train or case["group"] in dev_groups
           or (train[case["id"]]["statement"], train[case["id"]]["group"]) != (case["statement"], case["group"])]
    if bad:
        raise ValueError(f"{len(bad)} cases are not frozen TRAIN problems or touch a DEV group: {bad[:5]}")
    return digest


def step_cases(cases, step, batch, seed, order):
    """The theorems of one step. "cycle" walks the list; "shuffle" walks a new seeded permutation each epoch."""
    chosen = []
    for slot in range(step * batch, (step + 1) * batch):
        epoch, position = divmod(slot, len(cases))
        if order == "cycle":
            chosen.append(cases[position])
        elif order == "shuffle":
            ranked = sorted(cases, key=lambda c: hashlib.sha256(f"{seed}:{epoch}:{c['id']}".encode()).hexdigest())
            chosen.append(ranked[position])
        else:
            raise ValueError(f"Unknown theorem order {order!r}")
    if len({case["id"] for case in chosen}) != batch:
        raise ValueError("A step would repeat a theorem, and repeated theorems get repeated seeds")
    return chosen


def memory_preflight(model, length, limits):
    """Forward and backward through one sequence of the longest length a step can produce, before any sampling, so an
    out-of-memory error shows at start-up instead of in the middle of a run. Returns the peak GiB of this process."""
    import torch

    model.train()
    torch.cuda.reset_peak_memory_stats()
    row = {"sequence": [11] * length, "sampled_positions": list(range(length // 8, length))}
    logprobs, inside = trainer_logprobs(model, row, limits)
    logprobs[inside].sum().backward()
    model.zero_grad(set_to_none=True)
    model.eval()
    return torch.cuda.max_memory_allocated() / 2**30


def environment():
    from importlib.metadata import PackageNotFoundError, version

    import fast_rollout
    import verify

    def installed(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {"packages": {name: installed(name) for name in ("vllm", "torch", "transformers", "peft", "kernels")},
            "use_hub_kernels": os.environ.get("USE_HUB_KERNELS"),
            "code_sha256": {Path(m.__file__).name: digest_file(Path(m.__file__)) for m in (fast_rollout, verify)}
            | {Path(__file__).name: digest_file(Path(__file__))}}


def process_cpu_seconds(proc=Path("/proc"), me=None, ticks=None):
    """CPU seconds of this process and its descendants, summed by process name, from /proc (Linux only).

    Used to test whether the vLLM engine competes with the Lean REPLs for CPUs during the Lean phase (jobs 2557 and
    2559 show Lean wall times that vary 4-fold for the same number of checks).
    """
    if not proc.is_dir():
        return None
    ticks = ticks or os.sysconf("SC_CLK_TCK")
    me = me or os.getpid()
    table = {}
    for entry in proc.iterdir():
        if entry.name.isdigit():
            try:
                stat = (entry / "stat").read_text()
            except OSError:
                continue
            name, fields = stat[stat.index("(") + 1:stat.rindex(")")], stat[stat.rindex(")") + 2:].split()
            table[int(entry.name)] = (name, int(fields[1]), (int(fields[11]) + int(fields[12])) / ticks)
    mine, frontier = {me}, [me]
    while frontier:
        parent = frontier.pop()
        children = [pid for pid, (_, ppid, _) in table.items() if ppid == parent and pid not in mine]
        mine.update(children)
        frontier += children
    return {pid: (table[pid][0], table[pid][2]) for pid in mine if pid in table}


def cpu_delta(before, after):
    """CPU seconds used between two readouts, summed by process name.

    The delta is taken per process ID. A REPL restarts after 64 checks (verify.Verifier), and job 2564 showed that a
    total by name then drops and hides the REPL entry. A process that ended in between is counted in "ended", and the
    CPU it used in between is not measured.
    """
    if before is None or after is None:
        return None
    delta = {}
    for pid, (name, seconds) in after.items():
        used = seconds - (before[pid][1] if pid in before and before[pid][0] == name else 0.0)
        delta[name] = delta.get(name, 0.0) + used
    delta = {name: round(used, 2) for name, used in delta.items() if used > 0.01}
    ended = sum(pid not in after for pid in before)
    if ended:
        delta["ended"] = ended
    return delta


def save_atomic(path, value):
    temporary = path.with_name(path.name + ".tmp")
    save(temporary, value)
    os.replace(temporary, path)


def keep_committed(path, next_step, start):
    """On resume, move the rows of a step that started but never committed to a side file named for this start, so the
    main file holds committed steps only and no failed attempt is lost. This job is the one writer of the run."""
    if path.exists():
        rows = read_rows(path)
        dropped = [row for row in rows if row["step"] >= next_step]
        if dropped:
            side = path.with_name(f"{path.stem}.uncommitted-{start}{path.suffix}")
            side.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in dropped))
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows if row["step"] < next_step))
        os.replace(temporary, path)


def stop_reasons(report, rules):
    reasons = []
    if rules.get("max_outside_share") is not None and (report["outside_share"] or 0.0) > rules["max_outside_share"]:
        reasons.append(f"outside_share {report['outside_share']}")
    low, high = rules.get("importance_weight_range", (None, None))
    weight = report["mean_importance_weight"]
    if weight is not None and low is not None and not low <= weight <= high:
        reasons.append(f"mean_importance_weight {weight}")
    if rules.get("max_runtime_share") is not None and \
            report["runtime_failures"] / report["attempts"] > rules["max_runtime_share"]:
        reasons.append(f"runtime_failures {report['runtime_failures']}")
    return reasons


def run(root, args, protocol=None, load=load_policy, train_guard=check_train_cases):
    import torch

    job_started = time.monotonic()
    protocol = protocol or json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol[args.entry]
    out = root / config["run"]
    limits = config["limits"]
    cases = json.loads((root / config["cases"]).read_text())["cases"]
    if "case_ids" in config:  # Explicit TRAIN theorems, in the listed order.
        by_id = {case["id"]: case for case in cases}
        cases = [by_id[i] for i in config["case_ids"] if i in by_id]
    cases = cases[:config["theorems"]]
    if config["theorems_per_step"] > len(cases):
        raise ValueError("A step would repeat a theorem, and repeated theorems get repeated seeds")
    if len(cases) < config["theorems"] or any(not {"id", "group", "statement"} <= set(case) for case in cases):
        raise ValueError("The case file lacks theorems or an id, group or statement field")
    k, batch, order = config["attempts_per_theorem"], config["theorems_per_step"], config.get("order", "cycle")
    for step in range(config["steps"]):
        step_cases(cases, step, batch, config["seed"], order)  # Every step is checked before any compute.
    train_sha256 = train_guard(root, cases)
    base = Path(os.environ["QWEN_SNAPSHOT"])
    initial = root / config["initial_adapter"]
    state_path = out / "state.json"
    resume = getattr(args, "resume", False)
    if resume and not out.is_dir():
        raise ValueError("There is no run folder to resume")
    # A run that stopped before its first commit has no state file and starts again from step 0 in the same folder.
    state = json.loads(state_path.read_text()) if resume and state_path.exists() else \
        {"next_step": 0, "adapter": str(initial), "optimizer": None}
    job = os.environ["SLURM_JOB_ID"]
    start = f"{job}-{os.environ.get('SLURM_RESTART_COUNT', '0')}"  # A requeued job keeps its job id.
    if resume:
        for name in ("attempts.jsonl", "steps.jsonl"):
            keep_committed(out / name, state["next_step"], start)
    import verify
    verify.HEADER += "set_option autoImplicit false\n"
    # Preflight before the run folder exists: a failed start must not use up the run name (jobs 2553 and 2554).
    sampler = VllmSampler(base, gpu_memory_utilization=config["gpu_memory_utilization"], max_model_len=config["max_model_len"],
                          max_num_seqs=config["max_num_seqs"], logprobs_mode="processed_logprobs",
                          adapter=Path(state["adapter"]))
    context = sampler.check_context(cases, limits)
    model = load(base, Path(state["adapter"]))
    check_no_dropout(model)
    preflight_gib = memory_preflight(model, context, limits) if torch.cuda.is_available() else None
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=0.0)
    if state["optimizer"]:
        optimizer.load_state_dict(torch.load(state["optimizer"], map_location=params[0].device))
    if not resume:
        out.mkdir()
    (out / "tokens").mkdir(exist_ok=True)
    workers = args.workers or config["lean_workers"]
    save(out / f"run-config-{start}.json", {"lean_workers": workers, "lean_timeout_seconds": LEAN_TIMEOUT,
                                            "memory_preflight_peak_gib": preflight_gib,"protocol": config, "resume_state": state, "max_context_need": context,
                                          "initial_adapter_sha256": digest_file(initial / "adapter_model.safetensors"),
                                          "cases_sha256": digest_file(root / config["cases"]), "train_sha256": train_sha256,
                                          "environment": environment(), "slurm_job": job})
    token_budget = limits["reasoning_tokens"] + limits["suffix_tokens"]
    lora_id = 1
    with LeanPool(root / "cache/lean-runtime", out / "lean", workers, timeout=LEAN_TIMEOUT) as pool:
        first_step = state["next_step"]
        for step in range(first_step, config["steps"]):
            chosen = step_cases(cases, step, batch, config["seed"], order)
            attempts = [{"case": {**case, "prefix": case.get("prefix", "")}, "stream": attempt_seed(config["seed"] + step, f"{case['id']}:{j}")}
                        for case in chosen for j in range(k)]
            started = time.monotonic()
            rows, timing = sampler.sample(attempts, limits)
            sample_seconds = time.monotonic() - started
            started, cpu_before = time.monotonic(), process_cpu_seconds()
            # A body that reached the proof cap never closed its fence. With skip_lean_on_cap_hit it gets reward 0
            # without a Lean call: in 412 saved cap hits no proof passed, and they took 78% of the Lean time (job 2557).
            skip = config.get("skip_lean_on_cap_hit", False)
            checked = [r for r in rows if not (skip and r["proof_cap_hit"])]
            verdicts = iter(pool.check_many([(r["statement"], r["body"]) for r in checked]))
            for row in rows:
                row["verdict"] = dict(CAP_HIT_VERDICT) if skip and row["proof_cap_hit"] else next(verdicts)
            lean_seconds = time.monotonic() - started
            lean_cpu = cpu_delta(cpu_before, process_cpu_seconds())
            advantages, flat, runtime = group_advantages(rows, k)

            def write_rows():
                """Write the step's attempts and token data, also when the update fails, so no sample is lost."""
                for row, advantage in zip(rows, advantages, strict=True):
                    write_row(out / "attempts.jsonl", {**{key: row[key] for key in ("id", "group", "stream", "body",
                                                                                  "verdict", "proof_cap_hit", "thought_sampled")},
                                                       "step": step, "sampled_tokens": len(row["sampled_positions"]),
                                                       "advantage": advantage, "importance_weight": row.get("importance_weight"),
                                                       "repeated_lines": repeated_lines(row["body"])})
                if config.get("save_tokens", True):
                    # Token-level data, so importance weights and token counts can be recomputed offline.
                    with gzip.open(out / "tokens" / f"step-{step}-{start}.jsonl.gz", "wt") as handle:
                        for row in rows:
                            handle.write(json.dumps({key: row[key] for key in ("id", "stream", "sequence", "sampled_positions",
                                                                               "sampler_logprobs", "forced_closure_positions")}) + "\n")

            try:
                started = time.monotonic()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                weights, outside, used, updated_tokens, sampler_sum = [], 0, 0, 0, 0.0
                chunk_check = check_chunked(model, rows[0], limits) if step == first_step else None
                for row, advantage in zip(rows, advantages, strict=True):
                    sampler_sum += sum(row["sampler_logprobs"])
                    if not advantage:
                        continue
                    logprobs, inside = trainer_logprobs(model, row, limits)
                    outside += int((~inside).sum())
                    updated_tokens += int(inside.numel())
                    sampled = torch.tensor(row["sampler_logprobs"], device=logprobs.device)
                    loss, weight = policy_loss(logprobs[inside], sampled[inside], advantage, config["tis_clip"], token_budget)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite loss for {row['id']} at step {step}")
                    (loss / len(rows)).backward()
                    weights.append(weight.mean().item())
                    row["importance_weight"] = weights[-1]
                    used += 1
                sampled_total = timing["sampled_tokens"]
                report = {"step": step, "chunk_check_max_abs": chunk_check, "attempts": len(rows), "theorems": len(chosen),
                          "accepted": sum(r["verdict"]["status"] == "accepted" for r in rows),
                          "theorems_without_contrast": flat, "runtime_failures": runtime, "updated_attempts": used,
                          "sampled_tokens": sampled_total, "sample_seconds": sample_seconds, "lean_seconds": lean_seconds,
                          "lean_checks": len(checked), "lean_phase_cpu_seconds": lean_cpu, "duplicate_group_share": duplicate_share(rows),
                          "proof_cap_hits": sum(r["proof_cap_hit"] for r in rows),
                          "thought_cap_hits": sum(bool(r["forced_closure_positions"]) for r in rows),
                          "repeated_line_bodies": sum(repeated_lines(r["body"]) for r in rows),
                          "mean_sampler_logprob": sampler_sum / sampled_total if sampled_total else None,
                          "tokens_outside_trainer_support": outside, "updated_tokens": updated_tokens,
                          "outside_share": outside / updated_tokens if updated_tokens else None,
                          "mean_importance_weight": sum(weights) / len(weights) if weights else None,
                          "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None}
                if used:
                    norm = torch.nn.utils.clip_grad_norm_(params, config["grad_norm_clip"])
                    if not torch.isfinite(norm):
                        raise RuntimeError("Nonfinite policy gradient")
                    optimizer.step()
                    report["grad_norm"] = norm.item()
                    path = out / "adapters" / f"step-{step + 1}"
                    model.save_pretrained(path)
                    torch.save(optimizer.state_dict(), path / "optimizer.pt")
                    lora_id += 1
                    sampler.set_adapter(path, lora_id)
                    state = {"next_step": step + 1, "adapter": str(path), "optimizer": str(path / "optimizer.pt")}
                else:
                    state = {**state, "next_step": step + 1}
                report["update_seconds"] = time.monotonic() - started
                report["adapter"] = state["adapter"]
            except BaseException:
                write_rows()
                raise
            model.eval()
            write_rows()
            write_row(out / "steps.jsonl", report)
            save_atomic(state_path, state)  # The commit point of the step.
            print(json.dumps(report), flush=True)
            reasons = stop_reasons(report, config.get("stop_rules", {}))
            if reasons:
                raise RuntimeError(f"Stop rule at step {step}: {reasons}")
            budget = getattr(args, "max_seconds", None)
            if budget and step + 1 < config["steps"] and time.monotonic() - job_started > budget:
                # End between steps, before the Slurm limit can stop the job inside one; --resume continues.
                print(json.dumps({"paused": {"next_step": step + 1, "seconds": time.monotonic() - job_started}}), flush=True)
                break
        save(out / f"lean-pool-{start}.json", pool.stats())


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry", required=True)
    parser.add_argument("--workers", type=int, default=None, help="Lean REPLs; default: the entry's lean_workers")
    parser.add_argument("--resume", action="store_true", help="Continue the run from its last committed step")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="End cleanly after the first step that ends past this many seconds of the job")
    run(Path.cwd(), parser.parse_args())


if __name__ == "__main__":
    main()
