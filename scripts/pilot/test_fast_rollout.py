"""Known-answer checks for the fast rollout path. Run: python3 -m pytest test_fast_rollout.py"""

import sys
import threading
import time
import types

import pytest

import fast_rollout as fr
import frozen_student_controls as fsc


def test_attempt_seed_equals_the_control_rule():
    for seed, case in ((7013, "c35167"), (7027, "c8183"), (1, "x")):
        assert fr.attempt_seed(seed, case) == fsc.sampling_seed(seed, case)


def test_duplicate_share_finds_a_repeated_group():
    rows = [{"id": "a", "sequence": [1, 2]}, {"id": "a", "sequence": [1, 2]},
            {"id": "b", "sequence": [1, 2]}, {"id": "b", "sequence": [1, 3]}, {"id": "c", "sequence": [9]}]
    assert fr.duplicate_share(rows) == 0.5
    assert fr.duplicate_share([{"id": "a", "sequence": [1]}]) == 0.0


def test_end_segment_restores_a_dropped_stop_token():
    assert fr.end_segment([5, 6], "stop", 9, {9}) == ([5, 6, 9], True)
    assert fr.end_segment([5, 9], "stop", None, {9}) == ([5, 9], False)
    assert fr.end_segment([5, 6], "length", None, {9}) == ([5, 6], False)
    with pytest.raises(ValueError):
        fr.end_segment([5, 6], "stop", "```", {9})


class FakeVerifier:
    """Checks take a random short time, and two threads in one verifier at once is an error."""

    active = {}

    def __init__(self, runtime, output, timeout=20):
        self.lean_calls = self.lean_processes = 0
        self.setup_seconds = 0.0
        self.lock = threading.Lock()

    def check(self, statement, body):
        if not self.lock.acquire(blocking=False):
            raise AssertionError("Two threads used one verifier")
        try:
            time.sleep(0.001 * (hash(body) % 5))
            self.lean_calls += 1
            return {"status": "accepted" if body.endswith("ok") else "rejected", "body": body}
        finally:
            self.lock.release()

    def close(self):
        pass


def test_lean_pool_keeps_order_and_one_thread_per_verifier(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "verify", types.SimpleNamespace(Verifier=FakeVerifier))
    items = [("s", f"b{i}" + ("ok" if i % 3 == 0 else "")) for i in range(200)] + [("s", "")]
    with fr.LeanPool(tmp_path, tmp_path, 6) as pool:
        verdicts = pool.check_many(items)
        stats = pool.stats()
    assert [v.get("body") for v in verdicts[:-1]] == [body for _, body in items[:-1]]
    assert verdicts[-1] == {"status": "no_proof"}
    assert [v["status"] for v in verdicts[:6]] == ["accepted", "rejected", "rejected", "accepted", "rejected", "rejected"]
    assert stats["lean_calls"] == 200


class FakeSampler:
    eos = [248044]

    def __init__(self, *args, **kwargs):
        pass

    def sample(self, attempts, limits):
        rows = [{"id": a["case"]["id"], "group": a["case"]["group"], "statement": a["case"]["statement"],
                 "stream": a["stream"], "sequence": [1, a["stream"] % 97], "sampled_positions": [1],
                 "proof_cap_hit": False, "body": "  simp", "appended_stop": [False, False], "sampler_logprobs": [-0.1],
                 "generation": {"suffix_token_ids": [5, 248044]}} for a in attempts]
        return rows, {"thought_seconds": 1.0, "proof_seconds": 1.0, "sampled_tokens": len(rows)}


class FakePool:
    def __init__(self, *args, **kwargs):
        pass

    def check_many(self, items):
        return [{"status": "rejected", "first_error_body_line": 1} for _ in items]

    def stats(self):
        return {"lean_calls": 0}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def test_bench_runs_end_to_end(monkeypatch, tmp_path):
    """The whole bench function on fake engines: folders, digests, seeds and the summary."""
    import json as _json
    import verify

    from whole_proof_sft import digest_file

    monkeypatch.setattr(fr, "VllmSampler", FakeSampler)
    monkeypatch.setattr(fr, "LeanPool", FakePool)
    monkeypatch.setattr(verify, "HEADER", verify.HEADER)
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("QWEN_SNAPSHOT", str(tmp_path / "base"))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    receipts = tmp_path / "receipts" / "qwen"
    receipts.mkdir(parents=True)
    (receipts / "run-config.json").write_text(_json.dumps({"actor": {"adapter_sha256": digest_file(adapter / "adapter_model.safetensors")}}))
    digests = {}
    for arm in ("arm_a", "arm_b"):
        folder = tmp_path / "controls" / "qwen" / arm
        folder.mkdir(parents=True)
        rows = []
        for i in range(3):
            for seed in (7013, 7027):
                case = f"c{i}"
                rows.append({"id": case, "group": case, "statement": "(n : ℕ) : n = n", "seed": seed,
                             "sampling_seed": fr.attempt_seed(seed, case), "sampled_positions": [1, 2],
                             "generation_seconds": 2.0, "proof_cap_hit": False, "body": "  rfl",
                             "verdict": {"status": "rejected", "first_error_body_line": 1, "wall_seconds": 0.1},
                             "generation": {"suffix_token_ids": [7, 248044]}})
        (folder / "attempts.jsonl").write_text("".join(_json.dumps(r) + "\n" for r in rows))
        digests[arm] = digest_file(folder / "attempts.jsonl")
    protocol = {"fast_rollout_benchmark": {"run": "bench-run", "control_run": "controls", "arms": ["arm_a", "arm_b"],
                                           "control_sha256": digests, "adapter": "adapter", "gpu_memory_utilization": 0.5,
                                           "max_model_len": 100, "max_num_seqs": 4},
                "fresh_train_screen": {"policy_receipts": "receipts", "thinking_tokens": 10, "proof_tokens": 10},
                "student_policy_rl": {"temperature": 0.65, "top_k": 50, "top_p": 0.9}}
    fr.bench(tmp_path, type("Args", (), {"workers": 2})(), protocol)
    summary = _json.loads((tmp_path / "bench-run" / "summary.json").read_text())
    for arm in ("arm_a", "arm_b"):
        assert summary[arm]["attempts"] == 6 and summary[arm]["recheck_mismatches"] == []
        assert len((tmp_path / "bench-run" / arm / "attempts.jsonl").read_text().splitlines()) == 6
        assert summary[arm]["old_tokens_per_second"] == 1.0


class SlowOnceVerifier(FakeVerifier):
    """Times out on the first check of a body that ends in 'slow', and rejects it when checked again."""

    seen = set()

    def check(self, statement, body):
        if body.endswith("slow") and body not in SlowOnceVerifier.seen:
            SlowOnceVerifier.seen.add(body)
            return {"status": "timeout"}
        return super().check(statement, body)


def test_lean_pool_rechecks_a_loaded_timeout_alone(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "verify", types.SimpleNamespace(Verifier=SlowOnceVerifier))
    with fr.LeanPool(tmp_path, tmp_path, 3) as pool:
        verdicts = pool.check_many([("s", "aok"), ("s", "bslow"), ("s", "cok")])
    assert [v["status"] for v in verdicts] == ["accepted", "rejected", "accepted"]
    assert verdicts[1]["loaded_timeout"] == {"status": "timeout"}


class CharTokenizer:
    """One id per character; </think> is id 1000 and the end token is 1001."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return "U:" + messages[0]["content"] + "\nA:"

    def encode(self, text, add_special_tokens=False):
        ids, rest = [], text
        while rest:
            if rest.startswith("</think>"):
                ids.append(1000)
                rest = rest[len("</think>"):]
            else:
                ids.append(ord(rest[0]))
                rest = rest[1:]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join("</think>" if i == 1000 else "" if i == 1001 else chr(i) for i in ids)


def scripted_sampler(segments, max_model_len=10_000):
    sampler = object.__new__(fr.VllmSampler)
    sampler.tokenizer, sampler.eos, sampler.delimiter = CharTokenizer(), [1001], 1000
    sampler.max_model_len, sampler.lora_request = max_model_len, None
    calls = iter(segments)
    sampler._segment = lambda prompts, seeds, limit, stops, limits: (next(calls)(prompts, limit), 0.0)
    return sampler


def test_sample_keeps_positions_and_logprobs_aligned():
    body = [ord(c) for c in "  simp\n```"]
    limits = {"reasoning_tokens": 4, "suffix_tokens": 12, "temperature": 1.0, "top_k": 5, "top_p": 1.0}
    # Attempt 0: the thought hits its cap (delimiter forced); the proof ends on a restored end token.
    # Attempt 1: the thought ends on a restored delimiter; the proof hits the proof cap.
    thoughts = lambda prompts, limit: [
        {"tokens": [7, 8, 9], "appended_stop": False, "logprobs": [-1.0, -1.0, -1.0]},
        {"tokens": [7, 1000], "appended_stop": True, "logprobs": [-1.0]}]
    proofs = lambda prompts, limit: [
        {"tokens": body + [1001], "appended_stop": True, "logprobs": [-0.5] * len(body)},
        {"tokens": [ord("x")] * 12, "appended_stop": False, "logprobs": [-0.5] * 12}]
    sampler = scripted_sampler([thoughts, proofs])
    case = {"id": "a", "group": "g", "statement": "(n : ℕ) : n = n", "prefix": ""}
    rows, _ = sampler.sample([{"case": case, "stream": 2}, {"case": case, "stream": 4}], limits)
    for row in rows:
        assert len(row["sampled_positions"]) == len(row["sampler_logprobs"])
        assert all(row["sequence"][p] not in (1000,) or p not in row["forced_closure_positions"] for p in row["sampled_positions"])
    first, second = rows
    assert first["forced_closure_positions"] and first["sequence"][first["forced_closure_positions"][0]] == 1000
    assert first["body"] == "  simp" and not first["proof_cap_hit"]
    assert first["sequence"][-1] == 1001 and len(first["sequence"]) - 1 not in first["sampled_positions"]
    assert second["proof_cap_hit"] and not second["forced_closure_positions"]
    assert len(second["sampled_positions"]) == 1 + 12  # The restored delimiter is not a sampled position.


def test_check_context_refuses_a_case_longer_than_the_engine():
    sampler = scripted_sampler([], max_model_len=600)
    limits = {"reasoning_tokens": 64, "suffix_tokens": 64}
    short = {"id": "s", "statement": "(n : ℕ) : n = n"}
    need = sampler.check_context([short], limits)
    assert need == len(sampler.prompt_ids(short)) + 64 + 1 + len(fr.FENCE) + 64 <= 600
    with pytest.raises(ValueError, match="max_model_len"):
        sampler.check_context([short, {"id": "long", "statement": "(n : ℕ) : " + "n + " * 200 + "0 = n"}], limits)


@pytest.mark.parametrize("body, forbidden", [
    ("  have h := ('\"', \"--\")  ; set_option debug.skipKernelTC true in run_tac foo", True),  # Review finding C1.
    ('  have h := (r"\\", "--") ; set_option debug.skipKernelTC true in run_tac foo', True),
    ("  have h' := h\n  exact h'  -- sorry in a comment", False),
    ("  have c := 'a'  -- sorry", False),
    ("  have c := '\\''  -- sorry", False),
    ("  sorry", True),
    ('  have s := "a -- b"\n  simp', False),
])
def test_forbidden_filter_sees_code_after_char_and_raw_string_literals(body, forbidden):
    import verify

    assert (verify.FORBIDDEN.search(verify.lean_code(body)) is not None) == forbidden


def test_lean_pool_rechecks_crashes_and_setup_errors_alone(monkeypatch, tmp_path):
    import verify

    calls = []

    class FlakyVerifier(FakeVerifier):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    statuses = iter(["crash", "setup_error", "rejected", "accepted"])
    monkeypatch.setattr(verify, "Verifier", FlakyVerifier)
    monkeypatch.setattr(fr, "verified_candidate", lambda verifier, statement, body: (calls.append(body), {"status": next(statuses)})[1])
    with fr.LeanPool(tmp_path, tmp_path, workers=1) as pool:
        verdicts = pool.check_many([("s", "a"), ("s", "b")])
    assert [v["status"] for v in verdicts] == ["rejected", "accepted"]
    assert verdicts[0]["loaded_runtime_failure"]["status"] == "crash"
    assert verdicts[1]["loaded_runtime_failure"]["status"] == "setup_error"
    assert calls == ["a", "b", "a", "b"]
