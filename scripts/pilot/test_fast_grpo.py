"""Known-answer checks for the fast policy update. Run: PYTHONPATH=lean python3 -m pytest test_fast_grpo.py"""

import math

import pytest
import torch

import fast_grpo as fg
import fast_rollout as fr


class FixedLogits(torch.nn.Module):
    """Same next-token logits at every position, with the transformers layout: .model gives the final hidden states,
    .lm_head projects them, and forward(logits_to_keep=...) gives the logits of the selected positions."""

    def __init__(self, logits):
        super().__init__()
        self.model = Ones()
        self.lm_head = torch.nn.Linear(1, len(logits), bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.tensor(logits).unsqueeze(1))

    def forward(self, input_ids, logits_to_keep, use_cache):
        hidden = self.model(input_ids=input_ids, use_cache=False).last_hidden_state[0, logits_to_keep]
        return type("Out", (), {"logits": self.lm_head(hidden).unsqueeze(0)})()


class Ones(torch.nn.Module):
    def forward(self, input_ids, use_cache):
        return type("Out", (), {"last_hidden_state": torch.ones(1, input_ids.shape[1], 1)})()


LIMITS = {"temperature": 0.65, "top_k": 3, "top_p": 0.9}


def manual(logits, token, limits):
    """Temperature, then top-k, then top-p on the sorted probabilities, then renormalise."""
    scaled = [x / limits["temperature"] for x in logits]
    order = sorted(range(len(scaled)), key=lambda i: -scaled[i])[:limits["top_k"]]
    z = sum(math.exp(scaled[i]) for i in order)
    kept, before = [], 0.0
    for i in order:
        if before >= limits["top_p"]:
            break
        kept.append(i)
        before += math.exp(scaled[i]) / z
    if token not in kept:
        return None
    return scaled[token] - math.log(sum(math.exp(scaled[i]) for i in kept))


def test_trainer_and_parity_logprobs_equal_the_manual_rule():
    logits = [2.0, 1.0, 0.5, -1.0, 0.0]
    model = FixedLogits(logits)
    row = {"sequence": [0, 0, 1, 2, 0], "sampled_positions": [2, 3, 4]}
    trained, inside = fg.trainer_logprobs(model, row, LIMITS)
    parity = fr.recompute_logprobs(model, row, LIMITS)
    for value, keep, check, token in zip(trained.tolist(), inside.tolist(), parity, [1, 2, 0]):
        expected = manual(logits, token, LIMITS)
        if expected is None:
            assert not keep and check == float("-inf")
        else:
            assert keep and value == pytest.approx(expected, abs=1e-6) and check == pytest.approx(expected, abs=1e-6)


def test_top_p_cut_token_is_outside_and_finite():
    model = FixedLogits([5.0, 0.0, -0.1, -9.0])
    trained, inside = fg.trainer_logprobs(model, {"sequence": [0, 2], "sampled_positions": [1]}, LIMITS)
    assert inside.tolist() == [False]
    assert torch.isfinite(trained[inside]).all()


def test_group_advantages_skip_flat_groups():
    rows = [{"id": "a", "verdict": {"status": s}} for s in ("accepted", "rejected", "rejected", "rejected")]
    rows += [{"id": "b", "verdict": {"status": "rejected"}} for _ in range(4)]
    advantages, flat, runtime = fg.group_advantages(rows, 4)
    assert flat == 1 and runtime == 0 and advantages[4:] == [0.0] * 4
    assert advantages[:4] == pytest.approx([1.0, -1 / 3, -1 / 3, -1 / 3])
    with pytest.raises(ValueError):
        fg.group_advantages(rows[:3] + rows[4:5], 4)


def test_an_attempt_with_a_lean_runtime_failure_is_left_out():
    rows = [{"id": "a", "verdict": {"status": s}} for s in ("accepted", "timeout", "rejected", "rejected")]
    advantages, flat, runtime = fg.group_advantages(rows, 4)
    assert advantages == pytest.approx([1.0, 0.0, -0.5, -0.5]) and flat == 0 and runtime == 1
    rows = [{"id": "a", "verdict": {"status": s}} for s in ("accepted", "crash", "setup_error", "timeout")]
    assert fg.group_advantages(rows, 4) == ([0.0] * 4, 1, 3)  # One valid attempt has nothing to compare with.


def test_policy_loss_clips_the_weight_without_gradient():
    trainer = torch.tensor([-1.0, -2.0], requires_grad=True)
    sampler = torch.tensor([-1.0, -5.0])
    loss, weight = fg.policy_loss(trainer, sampler, 0.5, clip=2.0, token_budget=10)
    assert weight.tolist() == pytest.approx([1.0, 2.0])
    loss.backward()
    assert trainer.grad.tolist() == pytest.approx([-0.05, -0.1])


class TinyPolicy(torch.nn.Module):
    """A trainable stand-in with the transformers layout: an embedding as the body and a linear head."""

    def __init__(self, vocabulary=8, width=4):
        super().__init__()
        self.body = torch.nn.Embedding(vocabulary, width)
        self.lm_head = torch.nn.Linear(width, vocabulary, bias=False)
        self.saved = []

    def model(self, input_ids, use_cache):
        return type("Out", (), {"last_hidden_state": self.body(input_ids)})()

    def forward(self, input_ids, logits_to_keep, use_cache):
        hidden = self.body(input_ids)[0, logits_to_keep]
        return type("Out", (), {"logits": self.lm_head(hidden).unsqueeze(0)})()

    def save_pretrained(self, path):
        path.mkdir(parents=True)
        self.saved.append(path)


class StepSampler:
    def __init__(self, *args, cap_ids=(), **kwargs):
        self.adapters, self.cap_ids = [], set(cap_ids)

    def check_context(self, cases, limits):
        return 10

    def sample(self, attempts, limits):
        rows = []
        for a in attempts:
            accepted = a["case"]["id"] == "easy" and (a["stream"] // 2) % 2 == 0  # attempt seeds are even
            rows.append({"id": a["case"]["id"], "group": a["case"]["group"], "statement": "s", "stream": a["stream"],
                         "sequence": [1, 2, 3 + (a["stream"] // 2) % 5], "sampled_positions": [1, 2],
                         "proof_cap_hit": a["case"]["id"] in self.cap_ids, "forced_closure_positions": [],
                         "thought_sampled": 1, "body": "ok" if accepted else "no" if a["case"]["id"] == "easy" else "hard", "appended_stop": [False, False],
                         "sampler_logprobs": [-1.5, -1.5]})
        return rows, {"sampled_tokens": 2 * len(rows)}

    def set_adapter(self, path, lora_id):
        self.adapters.append((path, lora_id))


class VerdictPool:
    checked = []

    def __init__(self, *args, **kwargs):
        pass

    def check_many(self, items):
        VerdictPool.checked += [body for _, body in items]
        return [{"status": "accepted" if body == "ok" else "rejected"} for _, body in items]

    def stats(self):
        return {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


ENTRY = {"run": "rl", "limits": {"temperature": 1.0, "top_k": 8, "top_p": 1.0, "reasoning_tokens": 4, "suffix_tokens": 4},
         "cases": "cases.json", "theorems": 2, "initial_adapter": "adapter", "gpu_memory_utilization": 0.5,
         "max_model_len": 64, "max_num_seqs": 8, "learning_rate": 0.1, "attempts_per_theorem": 4,
         "theorems_per_step": 2, "steps": 2, "seed": 5, "tis_clip": 2.0, "grad_norm_clip": 1.0}


@pytest.fixture
def loop(monkeypatch, tmp_path):
    import json
    import verify

    monkeypatch.setattr(fg, "LeanPool", VerdictPool)
    monkeypatch.setattr(verify, "HEADER", verify.HEADER)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("QWEN_SNAPSHOT", str(tmp_path))
    (tmp_path / "adapter").mkdir()
    (tmp_path / "adapter" / "adapter_model.safetensors").write_bytes(b"w")
    (tmp_path / "cases.json").write_text(json.dumps({"cases": [{"id": "easy", "group": "g1", "statement": "s"},
                                                               {"id": "hard", "group": "g2", "statement": "s"}]}))

    def go(entry, sampler=None, policy=None, resume=False, guard=lambda root, cases: "train-digest", max_seconds=None):
        sampler = sampler or StepSampler()
        monkeypatch.setattr(fg, "VllmSampler", lambda *a, **k: sampler)
        policy = policy or TinyPolicy()
        fg.run(tmp_path, type("A", (), {"workers": 2, "entry": "grpo", "resume": resume, "max_seconds": max_seconds})(), {"grpo": entry},
               load=lambda base, adapter: policy, train_guard=guard)
        read = lambda name: [json.loads(line) for line in (tmp_path / entry["run"] / name).read_text().splitlines()]
        return sampler, policy, read

    return go


def test_run_updates_only_groups_with_contrast(loop):
    policy = TinyPolicy()
    before = policy.lm_head.weight.detach().clone()
    sampler, _, read = loop(ENTRY, policy=policy)
    steps = read("steps.jsonl")
    assert len(steps) == 2
    for step in steps:
        assert step["theorems_without_contrast"] == 1  # "hard" never succeeds
        assert step["updated_attempts"] == 4 and step["duplicate_group_share"] == 0.0
        assert step["updated_tokens"] > 0 and step["outside_share"] == step["tokens_outside_trainer_support"] / step["updated_tokens"]
    assert [lora_id for _, lora_id in sampler.adapters] == [2, 3]
    rows = read("attempts.jsonl")
    updated = [r for r in rows if r["advantage"]]
    assert sum(r["sampled_tokens"] for r in updated if r["step"] == 0) == steps[0]["updated_tokens"]
    assert all(r["importance_weight"] is not None for r in updated) and all(r["importance_weight"] is None for r in rows if not r["advantage"])
    assert not torch.equal(before, policy.lm_head.weight)
    # An explicit id list picks the theorems; a step that would repeat a theorem is refused.
    _, _, read = loop({**ENTRY, "run": "ids", "case_ids": ["hard", "easy"]})
    assert read("attempts.jsonl")[0]["id"] == "hard"
    with pytest.raises(ValueError, match="repeat a theorem"):
        loop({**ENTRY, "run": "one", "case_ids": ["easy"]})


def test_cap_hits_skip_lean_and_get_no_reward(loop):
    VerdictPool.checked = []
    _, _, read = loop({**ENTRY, "skip_lean_on_cap_hit": True}, sampler=StepSampler(cap_ids={"hard"}))
    assert len(VerdictPool.checked) == 8 and "hard" not in VerdictPool.checked  # Only "easy" attempts reach Lean.
    rows = read("attempts.jsonl")
    assert {r["verdict"]["status"] for r in rows if r["id"] == "hard"} == {"proof_cap_hit"}
    assert all(s["lean_checks"] == 4 and s["proof_cap_hits"] == 4 for s in read("steps.jsonl"))


def test_resume_continues_from_the_last_committed_step(loop, tmp_path, monkeypatch):
    import json

    policy = TinyPolicy()
    loop({**ENTRY, "steps": 1}, policy=policy)
    # A step that started and never committed leaves rows behind; resume must drop them.
    with (tmp_path / "rl" / "attempts.jsonl").open("a") as handle:
        handle.write(json.dumps({"step": 1, "id": "partial"}) + "\n")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")  # A requeued job keeps its id.
    sampler, _, read = loop({**ENTRY, "steps": 3}, policy=policy, resume=True)
    assert [s["step"] for s in read("steps.jsonl")] == [0, 1, 2]
    assert all(r["id"] != "partial" for r in read("attempts.jsonl")) and len(read("attempts.jsonl")) == 3 * 8
    assert [lora_id for _, lora_id in sampler.adapters] == [2, 3]  # New ids in the new engine.
    state = json.loads((tmp_path / "rl" / "state.json").read_text())
    assert state["next_step"] == 3 and state["adapter"].endswith("step-3")
    with pytest.raises(FileExistsError):
        loop({**ENTRY, "steps": 1})  # A fresh start never reuses a run folder.


def test_stop_rule_ends_the_run_after_the_step_is_saved(loop, tmp_path):
    with pytest.raises(RuntimeError, match="Stop rule at step 0"):
        loop({**ENTRY, "stop_rules": {"importance_weight_range": [1.5, 2.0]}})
    assert len((tmp_path / "rl" / "steps.jsonl").read_text().splitlines()) == 1


def test_train_guard_and_dropout_guard_stop_the_run(loop):
    def guard(root, cases):
        raise ValueError("not TRAIN")
    with pytest.raises(ValueError, match="not TRAIN"):
        loop(ENTRY, guard=guard)
    leaky = TinyPolicy()
    leaky.drop = torch.nn.Dropout(0.1)
    with pytest.raises(ValueError, match="Dropout"):
        loop({**ENTRY, "run": "leaky"}, policy=leaky)


def test_check_train_cases_compares_id_statement_group_and_dev(monkeypatch, tmp_path):
    import grader_pilot
    import whole_proof_sft

    (tmp_path / "graph-v1").mkdir()
    (tmp_path / "graph-v1" / "train-catalogue-v4.sha256").write_text("abc  x\n")
    train = {"t1": {"statement": "s1", "group": "g1"}, "t2": {"statement": "s2", "group": "gd"}}
    monkeypatch.setattr(whole_proof_sft, "frozen_train", lambda root, catalogue, expected: (train, [], "digest"))
    monkeypatch.setattr(grader_pilot, "stable_problems", lambda root: ({}, {"d1": {"group": "gd"}}))
    assert fg.check_train_cases(tmp_path, [{"id": "t1", "statement": "s1", "group": "g1"}]) == "digest"
    for bad in ({"id": "t9", "statement": "s1", "group": "g1"}, {"id": "t1", "statement": "changed", "group": "g1"},
                {"id": "t2", "statement": "s2", "group": "gd"}):
        with pytest.raises(ValueError, match="not frozen TRAIN"):
            fg.check_train_cases(tmp_path, [bad])


def test_shuffled_order_is_a_seeded_permutation_per_epoch():
    cases = [{"id": str(i)} for i in range(6)]
    epoch0 = [c["id"] for step in range(3) for c in fg.step_cases(cases, step, 2, 9, "shuffle")]
    epoch1 = [c["id"] for step in range(3, 6) for c in fg.step_cases(cases, step, 2, 9, "shuffle")]
    assert sorted(epoch0) == sorted(epoch1) == [str(i) for i in range(6)] and epoch0 != epoch1
    assert epoch0 == [c["id"] for step in range(3) for c in fg.step_cases(cases, step, 2, 9, "shuffle")]
    with pytest.raises(ValueError, match="repeat a theorem"):
        [fg.step_cases(cases[:5], step, 2, 9, "shuffle") for step in range(10)]


def test_repeated_lines_follows_the_audit_rule():
    assert fg.repeated_lines("  simp\n" * 6) and not fg.repeated_lines("  simp\n  ring\n")
    assert not fg.repeated_lines("\n".join(f"  have h{i} := h_seq {i}" for i in range(8)))


def test_chunked_logprobs_equal_one_pass_and_carry_gradient():
    torch.manual_seed(0)
    policy = TinyPolicy(vocabulary=8, width=4)
    row = {"sequence": [1, 2, 3, 4, 5, 6, 7, 0, 1], "sampled_positions": [2, 3, 4, 5, 6, 7, 8]}
    limits = {"temperature": 0.65, "top_k": 5, "top_p": 0.9}
    whole, inside = fr.sampled_logprobs(policy, row, limits, chunk=100)
    parts, inside_parts = fr.sampled_logprobs(policy, row, limits, chunk=2, grad=True)
    assert torch.allclose(whole, parts.detach()) and torch.equal(inside, inside_parts)
    assert fr.check_chunked(policy, row, limits) < 1e-6
    parts[inside_parts].sum().backward()
    assert policy.lm_head.weight.grad is not None and policy.body.weight.grad is not None


def test_process_cpu_seconds_reads_descendants_and_delta_survives_a_repl_restart(tmp_path):
    def stat(pid, name, ppid, utime, stime):
        (tmp_path / str(pid)).mkdir()
        fields = ["S", str(ppid)] + ["0"] * 9 + [str(utime), str(stime)] + ["0"] * 5
        (tmp_path / str(pid) / "stat").write_text(f"{pid} ({name}) " + " ".join(fields))
    stat(10, "python", 1, 100, 50)
    stat(11, "VLLM::EngineCore", 10, 300, 0)
    stat(12, "repl", 10, 20, 0)
    stat(13, "repl", 12, 5, 5)   # A grandchild counts too.
    stat(14, "other user) (x", 1, 999, 0)  # Not a descendant; a ")" in the name must not break parsing.
    totals = fg.process_cpu_seconds(tmp_path, me=10, ticks=100)
    assert {pid: name for pid, (name, _) in totals.items()} == {10: "python", 11: "VLLM::EngineCore", 12: "repl", 13: "repl"}
    assert [totals[pid][1] for pid in (10, 11, 12, 13)] == pytest.approx([1.5, 3.0, 0.2, 0.1])
    # REPL 12 is replaced by REPL 15 between readouts (job 2564): the new REPL's time counts, the old one ends.
    before = {10: ("python", 1.0), 11: ("VLLM::EngineCore", 3.0), 12: ("repl", 5.0), 13: ("repl", 0.05)}
    after = {10: ("python", 1.5), 11: ("VLLM::EngineCore", 3.0), 13: ("repl", 0.1), 15: ("repl", 2.0)}
    assert fg.cpu_delta(before, after) == {"python": 0.5, "repl": 2.05, "ended": 1}


def test_a_failed_update_keeps_its_samples_and_resume_moves_them_aside(loop, tmp_path, monkeypatch):
    import gzip
    import json

    broken = TinyPolicy()
    with torch.no_grad():
        broken.lm_head.weight.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="Nonfinite"):
        loop(ENTRY, policy=broken)
    run = tmp_path / "rl"
    assert len((run / "attempts.jsonl").read_text().splitlines()) == 8 and not (run / "state.json").exists()
    with gzip.open(run / "tokens" / "step-0-1-0.jsonl.gz", "rt") as handle:
        assert len(handle.read().splitlines()) == 8
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    _, _, read = loop(ENTRY, resume=True)
    assert [s["step"] for s in read("steps.jsonl")] == [0, 1]
    assert len((run / "attempts.uncommitted-1-1.jsonl").read_text().splitlines()) == 8
    assert len(read("attempts.jsonl")) == 16


def test_time_budget_pauses_between_steps_and_resume_finishes(loop, monkeypatch):
    _, _, read = loop({**ENTRY, "steps": 3}, max_seconds=1e-9)
    assert [s["step"] for s in read("steps.jsonl")] == [0]
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    _, _, read = loop({**ENTRY, "steps": 3}, resume=True)
    assert [s["step"] for s in read("steps.jsonl")] == [0, 1, 2]
