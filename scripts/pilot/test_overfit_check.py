"""Known-answer checks for the small-subset overfit check. Run: python3 -m pytest test_overfit_check.py"""

import json
import math
import sys
import types

import pytest

import fresh_train_screen as fts
import frozen_student_controls as fsc
import grader_pilot
import overfit_check as oc
import whole_proof_sft
from whole_proof_sft import digest_file, save, seed_order

DELIMITER, END = 4, 2
FENCE = "\n\n```lean\n"
FENCES = {"qwen": [271, 71093, 2588, 198], "ouro": [198, 198, 3725, 5964, 3805]}
PREFIXES = {"qwen": "", "ouro": " "}
REFERENCES = {"a1": "  simp", "a2": "  omega", "a3": "  rfl", "b1": "  intro h\n  exact h", "b2": "  decide",
              "b3": "  trivial"}
CELLS = {"a": ("Congruences", "short"), "b": ("Divisibility", "long")}
PROTOCOL = {"whole_proof_sft": {"seed": 5, "grad_accum": 2, "learning_rate": 0.0002, "lora_rank": 8, "lora_alpha": 16,
                                "train_context_tokens": 2048},
            "expanded_whole_proof_sft": {"examples_per_length_band": {"short": 72}},
            "ouro_sft": {"depth": 4, "train_context_tokens": 3072},
            "student_policy_rl": {"temperature": 0.65, "top_k": 50, "top_p": 0.9, "suffix_tokens": 768},
            "fresh_train_screen": {"thinking_tokens": 4096, "proof_tokens": 4096, "policy_receipts": "receipts"}}
SURE, LOW = math.log(0.99), math.log(0.3)


def number_of(item):
    return int(item[1]) + (10 if item[0] == "b" else 0)


def sft_row(item, model):
    """A row whose target holds a plan, the delimiter, the fence of the student, a body and the end token."""
    number = number_of(item)
    concept, band = CELLS[item[0]]
    return {"id": item, "group": f"g-{item}", "concept": concept, "band": band, "proof_id": f"{item}_p0",
            "prefix_tokens": [1, 100 + number, 3],
            "target_tokens": [50, 60 + number, DELIMITER] + FENCES[model] + [70 + number, 80 + number, 90, END]}


def workspace(root):
    cases = [{"id": item, "group": f"g-{item}", "statement": f": True -- {item}", "concept": CELLS[item[0]][0],
              "band": CELLS[item[0]][1], "proof_id": f"{item}_p0", "solver": {"outcome": "solver_unsolved"},
              "reference_body_sha256": fsc.body_digest(body)} for item, body in REFERENCES.items()]
    (root / "controls/qwen/in_sample_greedy").mkdir(parents=True)
    save(root / "controls/cases.json", {"cases": cases})
    sources = {}
    for model in fts.MODELS:
        path = root / f"{model}-rows.jsonl"
        path.write_text("".join(json.dumps(sft_row(item, model)) + "\n" for item in REFERENCES))
        sources[model] = {"path": path.name, "sha256": digest_file(path)}
    save(root / "model-revisions.json", {grader_pilot.ACTOR: "rev"})
    (root / "receipts/qwen").mkdir(parents=True)
    save(root / "receipts/qwen/run-config.json", {"actor": {"actor_revision": "rev"}})
    config = {"run": "run", "controls_run": "controls", "panel_sha256": digest_file(root / "controls/cases.json"),
              "theorems_per_cell": 2, "passes": 3, "memorised_probability_floor": 0.9, "minimum_memorised_rows": 2,
              "decode_gap_tolerance": 1.0, "decode_control_floor": 0.2,
              "seed": 7013, "case_prefix": PREFIXES, "sft_rows": sources, "screen_rows": {}}
    return config, root / "run"


class Tokenizer:
    """A stub tokenizer. It decodes the tokens after the delimiter of a row: the fence, the body, the closing fence."""

    def __init__(self, model):
        self.model = model

    def encode(self, text, add_special_tokens=False):
        return [DELIMITER] if text == "</think>" else {FENCE + PREFIXES[self.model]: FENCES[self.model]}[text]

    def decode(self, tokens, skip_special_tokens=False):
        fence = FENCES[self.model]
        assert tokens[:len(fence)] == fence and skip_special_tokens is False
        item = next(name for name in REFERENCES if 70 + number_of(name) == tokens[len(fence)])
        return FENCE + REFERENCES[item] + "\n```" + "<|im_end|>\nMore text ```" * (END in tokens)


class Actor:
    """A stub student. outputs maps a theorem to (tokens after the prompt, Lean body). model names its network."""

    def __init__(self, family, outputs, network=None):
        self.tokenizer, self.family, self.outputs, self.closed = Tokenizer(family), family, outputs, False
        self.model = network or family

    def close(self):
        self.closed = True


class Verifier:
    """Accepts a body if it is the stored reference of the theorem, except for the theorems in slow."""
    slow = set()

    def __init__(self, *paths):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *details):
        return False

    def status(self, item, body):
        if item in self.slow:
            return "timeout"
        return "accepted" if fsc.body_digest(body) == fsc.body_digest(REFERENCES[item]) else "rejected"

    def check(self, statement, body):
        return {"status": self.status(statement.rsplit(" ", 1)[-1], body), "lean_calls": 1}


def episode(actor, verifier, item, stream, limits):
    """A greedy step has one token to choose from. A sampled step of this stub has two."""
    assert limits["top_k"] in (1, 50) and limits["suffix_tokens"] == 4096 and item["prefix"] == PREFIXES[actor.family]
    trained = sft_row(item["id"], actor.family)
    generated, body = actor.outputs[item["id"]]
    prompt, fence = trained["prefix_tokens"], FENCES[actor.family]
    cut = generated.index(DELIMITER) + 1
    thought, tail = generated[:cut], generated[cut + len(fence):]
    assert generated[cut:cut + len(fence)] == fence
    positions = list(range(len(prompt), len(prompt) + cut))
    positions += list(range(len(prompt) + cut + len(fence), len(prompt) + len(generated)))
    status = verifier.status(item["id"], body)
    width = 1 if limits["top_k"] == 1 else 2
    return {"id": item["id"], "group": item["group"], "statement": item["statement"], "seed": stream, "prompt": "p",
            "context_ids": prompt + thought, "sequence": prompt + generated, "sampled_positions": positions,
            "supports": [{"ids": [token] * width} for token in thought + tail], "forced_closure_positions": [],
            "thought_sampled": len(thought), "proof_cap_hit": False, "body": body, "generation_seconds": 0.5,
            "verdict": {"status": status, "lean_calls": 2, "first_error": None if status == "accepted" else "x"},
            "generation": {"text": "", "prefix_token_ids": fence, "suffix_token_ids": tail, "seed": stream + 1}}


def copy_of(item, model, extra=()):
    """The output of a student that has memorised the row: the SFT target, then the tokens that follow the end."""
    return sft_row(item, model)["target_tokens"] + list(extra), REFERENCES[item]


def other(item, model):
    """An output that leaves the SFT target three tokens before its end."""
    target = sft_row(item, model)["target_tokens"]
    return target[:-3] + [999, 998, END], "  sorry_not"


def test_the_sub_panel_takes_the_first_theorems_of_each_cell(tmp_path):
    config, _ = workspace(tmp_path)
    assert [case["id"] for case in oc.sub_panel(tmp_path, config)] == ["a1", "a2", "b1", "b2"]
    assert [case["id"] for case in oc.sub_panel(tmp_path, {**config, "theorems_per_cell": 1})] == ["a1", "b1"]
    with pytest.raises(ValueError):          # a cell has three theorems
        oc.sub_panel(tmp_path, {**config, "theorems_per_cell": 4})
    with pytest.raises(ValueError):
        oc.sub_panel(tmp_path, {**config, "panel_sha256": "0" * 64})


def test_the_sft_rows_are_the_rows_of_the_student_and_hold_the_reference_proof(tmp_path):
    config, _ = workspace(tmp_path)
    cases = oc.sub_panel(tmp_path, config)
    rows = oc.sft_rows(tmp_path, config, "ouro", cases)
    assert list(rows) == ["a1", "a2", "b1", "b2"] and all(rows[item]["id"] == item for item in rows)
    assert all(row["target_tokens"][3:8] == FENCES["ouro"] for row in rows.values())      # the rows of the Ouro file
    with pytest.raises(ValueError):          # the case names another proof than the SFT row
        oc.sft_rows(tmp_path, config, "qwen", [{**cases[0], "proof_id": "a1_p1"}] + cases[1:])
    broken = {**config, "sft_rows": {"qwen": {**config["sft_rows"]["qwen"], "sha256": "0" * 64}}}
    with pytest.raises(ValueError):
        oc.sft_rows(tmp_path, broken, "qwen", cases)


def test_the_ouro_settings_add_the_depth_and_the_longer_context():
    assert oc.sft_settings(PROTOCOL, "qwen") == {**PROTOCOL["whole_proof_sft"], "examples_per_length_band": {"short": 72}}
    ouro = oc.sft_settings(PROTOCOL, "ouro")
    assert ouro["depth"] == 4 and ouro["train_context_tokens"] == 3072 and ouro["learning_rate"] == 0.0002


def test_the_body_of_a_perfect_generation_is_the_text_before_the_first_closing_fence(monkeypatch):
    monkeypatch.setitem(sys.modules, "verify", types.SimpleNamespace(Verifier=Verifier))
    for model in fts.MODELS:
        for item, body in REFERENCES.items():
            assert oc.perfect_body(Tokenizer(model), sft_row(item, model)["target_tokens"], FENCES[model]) == body
    target = sft_row("b1", "ouro")["target_tokens"]
    with pytest.raises(ValueError):          # the tokens that inference forces are not the tokens of the row
        oc.perfect_body(Tokenizer("ouro"), target, FENCES["qwen"])
    with pytest.raises(ValueError):          # no reasoning delimiter
        oc.perfect_body(Tokenizer("ouro"), [token for token in target if token != DELIMITER], FENCES["ouro"])


def test_the_qwen_tokenizer_has_the_pinned_revision(tmp_path, monkeypatch):
    workspace(tmp_path)
    calls = []

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **options):
            calls.append((name, options))
            return "qwen tokenizer"

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=AutoTokenizer))
    monkeypatch.setattr(oc, "ouro_source", lambda root: ("source", {"revision": "ouro-rev"}, "ouro tokenizer"))
    assert oc.student_tokenizer(tmp_path, "qwen", PROTOCOL) == "qwen tokenizer"
    assert calls == [(grader_pilot.ACTOR, {"revision": "rev", "local_files_only": True})]
    assert oc.student_tokenizer(tmp_path, "ouro", PROTOCOL) == "ouro tokenizer" and len(calls) == 1


def test_the_sure_prefix_stops_at_the_first_token_that_is_not_the_top_token_above_the_floor():
    target, sure = [7, 8, 9], [math.log(0.99)] * 3
    assert oc.replay_summary(target, [7, 8, 9], sure, 0.9) == {
        "target_tokens": 3, "top1_equal": 3, "first_difference": None, "sure_prefix": 3,
        "mean_loss": pytest.approx(-math.log(0.99)), "lowest_target_probability": pytest.approx(0.99), "memorised": True}
    different = oc.replay_summary(target, [7, 5, 6], [math.log(0.99), math.log(0.2), math.log(0.1)], 0.9)
    assert (different["top1_equal"], different["first_difference"], different["memorised"]) == (1, 1, False)
    assert different["sure_prefix"] == 1 and different["lowest_target_probability"] == pytest.approx(0.1)
    low = oc.replay_summary(target, [7, 8, 9], [math.log(0.99), math.log(0.6), math.log(0.99)], 0.9)
    assert (low["top1_equal"], low["first_difference"], low["memorised"]) == (3, None, False)   # the top token, below the floor
    assert low["sure_prefix"] == 1                                               # the floor ends the sure prefix
    late = oc.replay_summary(target, [7, 8, 5], [math.log(0.99), math.log(0.6), math.log(0.01)], 0.5)
    assert (late["sure_prefix"], late["first_difference"]) == (2, 2)
    first = oc.replay_summary(target, [5, 8, 9], [math.log(0.2), math.log(0.99), math.log(0.99)], 0.9)
    assert (first["sure_prefix"], first["first_difference"], first["top1_equal"]) == (0, 0, 2)
    assert oc.replay_summary(target, [7, 8, 9], [math.log(0.9)] * 3, 0.9 - 1e-12)["memorised"]
    second = oc.replay_summary(target, [7, 5, 9], [math.log(0.99), math.log(0.4), math.log(0.99)], 0.3)
    assert second["memorised"] is False and second["sure_prefix"] == 1     # above a low floor, and not the top token
    with pytest.raises(ValueError):          # a replay of another length is not a replay of this row
        oc.replay_summary(target, [7, 8], sure, 0.9)


def test_the_common_prefix_stops_at_the_first_difference():
    assert oc.common_prefix([1, 2, 3], [1, 2, 3, 4]) == 3 and oc.common_prefix([1, 2, 3, 4], [1, 2, 3]) == 3
    assert oc.common_prefix([1, 9, 3], [1, 2, 3]) == 1 and oc.common_prefix([], [1]) == 0
    assert oc.common_prefix([5, 2, 3], [1, 2, 3]) == 0


def test_the_decode_summary_counts_the_tokens_outside_their_support():
    # Six sampled tokens: three of the thought at positions 3 to 5, three of the proof at positions 9 to 11.
    tokens, positions = [7, 8, 9, 7, 8, 9], [3, 4, 5, 9, 10, 11]
    supports, gaps = [[7], [8, 9], [1], [7], [2], [9]], [9.0, -0.5, 0.4, 0.0, 3.0, 0.0]
    summary = oc.decode_summary(tokens, positions, supports, gaps, 1.0)
    assert summary == {"sampled_tokens": 6, "outside": 2, "first_outside": 2, "far_outside": 1, "first_far_outside": 4,
                       "largest_gap": 3.0,                 # the gap of a token inside its support does not count
                       "control_pairs": 4,                 # position 9 does not follow position 5
                       "control_outside": 3,               # token 9 is in the support of the position before it
                       "by_thousand": {"0": {"tokens": 6, "outside": 2, "far_outside": 1}}}
    assert oc.decode_summary(tokens, positions, supports, gaps, 3.0)["far_outside"] == 0        # at the tolerance
    near = oc.decode_summary(tokens, positions, supports, gaps, 0.3)
    assert (near["far_outside"], near["first_far_outside"], near["outside"]) == (2, 2, 2)
    late = oc.decode_summary([1] * 1001, list(range(1001)), [[1]] * 1000 + [[2]], [0.0] * 1000 + [5.0], 1.0)
    assert late["by_thousand"] == {"0": {"tokens": 1000}, "1": {"tokens": 1, "outside": 1, "far_outside": 1}}
    assert (late["first_outside"], late["control_pairs"], late["control_outside"]) == (1000, 1000, 0)
    assert oc.decode_summary([], [], [], [], 1.0) == {
        "sampled_tokens": 0, "outside": 0, "first_outside": None, "far_outside": 0, "first_far_outside": None,
        "largest_gap": 0.0, "control_pairs": 0, "control_outside": 0, "by_thousand": {}}
    for short in ((tokens, positions, supports, gaps[:-1]), (tokens, positions[:-1], supports, gaps),
                  (tokens, positions, supports[:-1], gaps)):
        with pytest.raises(ValueError):      # one value for each sampled token
            oc.decode_summary(*short, 1.0)


def real_sampler(monkeypatch):
    """Let support_gaps import the sampler class of the screen. The laptop has no Lean verifier module."""
    monkeypatch.setitem(sys.modules, "verify", types.SimpleNamespace(Verifier=None, HEADER=""))
    monkeypatch.delitem(sys.modules, "student_policy_rl", raising=False)


def test_the_support_is_the_support_of_the_sampler_of_the_screen(monkeypatch):
    import torch

    real_sampler(monkeypatch)
    try:
        # Logits divided by the temperature 0.5: 4, 2, 0, -2, 6, 1. The three highest have the probabilities 0.867,
        # 0.117 and 0.016, and top-p 0.9 removes the third.
        logits = torch.tensor([[2.0, 1.0, 0.0, -1.0, 3.0, 0.5]] * 4)
        saved, sampled = torch.tensor([0, 4, 1, 3]), {"temperature": 0.5, "top_k": 3, "top_p": 0.9}
        assert oc.support_gaps(logits, saved, sampled) == ([[4, 0]] * 4, [0.0, -2.0, 2.0, 6.0])
        assert oc.support_gaps(logits, saved, {**sampled, "top_k": 1}) == ([[4]] * 4, [2.0, 0.0, 4.0, 8.0])
        assert oc.support_gaps(logits, saved, {**sampled, "top_p": 1.0})[0] == [[4, 0, 1]] * 4
        # At temperature 1.0 the three probabilities are 0.665, 0.245 and 0.090, and top-p 0.9 removes the third again.
        assert oc.support_gaps(logits, saved, {**sampled, "temperature": 1.0}) == ([[4, 0]] * 4, [0.0, -1.0, 1.0, 3.0])
        half = oc.support_gaps(logits.to(torch.bfloat16), saved, sampled)       # the Qwen logits are bfloat16
        assert half == ([[4, 0]] * 4, [0.0, -2.0, 2.0, 6.0])
    finally:
        sys.modules.pop("student_policy_rl", None)


def test_the_decode_pass_reads_the_logits_before_each_sampled_position(monkeypatch):
    import torch

    class Network(torch.nn.Module):
        """After a token, the next token of the cycle 0 to 5 gets the logit 10 and each other token gets 0."""

        def __init__(self):
            super().__init__()
            self.weight, self.calls = torch.nn.Parameter(torch.zeros(1)), []

        def forward(self, input_ids, logits_to_keep, use_cache):
            assert use_cache is False
            self.calls.append(logits_to_keep.tolist())
            following = (input_ids[0, logits_to_keep] + 1) % 6
            return types.SimpleNamespace(logits=torch.zeros(len(following), 6).scatter(1, following[:, None], 10.0)[None])

    real_sampler(monkeypatch)
    try:
        # The attempt follows the cycle, except at position 4, where the saved token is 5 and the cycle gives 4.
        row = {"sequence": [0, 1, 2, 3, 5, 5, 0, 1, 2], "sampled_positions": [2, 3, 4, 6, 7, 8]}
        network, greedy = Network(), {"temperature": 0.5, "top_k": 1, "top_p": 0.9}
        supports, gaps = oc.decode_row(network, row, greedy, chunk=4)
        assert supports == [[2], [3], [4], [0], [1], [2]] and gaps == [0.0, 0.0, 20.0, 0.0, 0.0, 0.0]
        assert network.calls == [[1, 2, 3, 5], [6, 7]]                 # the position before each sampled position
        assert oc.decode_row(Network(), row, greedy) == (supports, gaps)            # one chunk gives the same rows
        assert oc.decode_row(Network(), row, {**greedy, "top_k": 3}) == (supports, gaps)   # sampled: one token is kept
        tokens = [row["sequence"][position] for position in row["sampled_positions"]]
        summary = oc.decode_summary(tokens, row["sampled_positions"], supports, gaps, 1.0)
        assert (summary["outside"], summary["first_far_outside"], summary["control_pairs"]) == (1, 2, 4)
        assert summary["control_outside"] == 4                         # the control is one position off: each token is outside
    finally:
        sys.modules.pop("student_policy_rl", None)


def test_the_decode_report_adds_the_rows_and_checks_the_control():
    def row(item, tokens, outside, far, pairs, control, gap, thousands):
        return {"id": item, "sampled_tokens": tokens, "outside": outside, "far_outside": far, "control_pairs": pairs,
                "control_outside": control, "largest_gap": gap, "by_thousand": thousands}

    rows = [row("a1", 6, 2, 1, 4, 3, 3.0, {"0": {"tokens": 6, "outside": 2, "far_outside": 1}}),
            row("a2", 1001, 1, 0, 1000, 100, 0.5, {"0": {"tokens": 1000}, "1": {"tokens": 1, "outside": 1}})]
    attempts = [{"id": "a1", "sampled_positions": [0] * 6}, {"id": "a2", "sampled_positions": [0] * 1001}]
    report = oc.decode_report(rows, attempts, {"decode_control_floor": 0.2})
    assert report == {"rows": 2, "sampled_tokens": 1007, "outside": 3, "far_outside": 1, "control_pairs": 1004,
                      "control_outside": 103, "rows_with_far_outside": ["a1"], "largest_gap": 3.0,
                      "control_share": pytest.approx(103 / 1004), "sensitive": False,
                      "by_thousand": {"0": {"tokens": 1006, "outside": 2, "far_outside": 1},
                                      "1": {"tokens": 1, "outside": 1}}}
    assert oc.decode_report(rows, attempts, {"decode_control_floor": 0.1})["sensitive"] is True
    fifth = [row("a1", 6, 0, 0, 5, 1, 0.0, {"10": {"tokens": 1}, "2": {"tokens": 5}})]
    exact = oc.decode_report(fifth, attempts[:1], {"decode_control_floor": 0.2})
    assert exact["sensitive"] is True and list(exact["by_thousand"]) == ["2", "10"]      # at the floor, in number order
    empty = oc.decode_report([row("a1", 6, 0, 0, 0, 0, 0.0, {})], attempts[:1], {"decode_control_floor": 0.0})
    assert (empty["control_share"], empty["rows_with_far_outside"], empty["largest_gap"]) == (0.0, [], 0.0)
    for other_attempts in (attempts[:1], attempts[::-1], [attempts[0], {"id": "a2", "sampled_positions": [0] * 7}]):
        with pytest.raises(ValueError):      # the decode rows are not the rows of these attempts
            oc.decode_report(rows, other_attempts, {"decode_control_floor": 0.2})


def attempt(item, model, generated, body, status="accepted"):
    actor = Actor(model, {item: (generated, body)})
    verdict = types.SimpleNamespace(status=lambda *_: status)
    case = {"id": item, "group": f"g-{item}", "statement": ": True", "prefix": PREFIXES[model]}
    return episode(actor, verdict, case, 7013, {"top_k": 1, "suffix_tokens": 4096})


def test_an_attempt_is_compared_with_the_sft_row_of_its_theorem():
    trained, digest = sft_row("b1", "qwen"), fsc.body_digest(REFERENCES["b1"])
    exact = oc.attempt_check(attempt("b1", "qwen", *copy_of("b1", "qwen", extra=[198, 6])), trained, digest)
    assert exact == {"id": "b1", "status": "accepted", "proof_cap": False, "prompt_equal": True, "target_tokens": 11,
                     "generated_tokens": 13, "common_prefix": 11, "reproduced": True, "body_is_reference": True}
    changed = oc.attempt_check(attempt("b1", "qwen", *other("b1", "qwen"), status="rejected"), trained, digest)
    assert (changed["common_prefix"], changed["reproduced"], changed["body_is_reference"]) == (8, False, False)
    short = oc.attempt_check(attempt("b1", "qwen", sft_row("b1", "qwen")["target_tokens"][:-1], "  intro h\n  exact h  "),
                             trained, digest)
    assert (short["common_prefix"], short["reproduced"], short["body_is_reference"]) == (10, False, True)
    moved = attempt("b1", "qwen", *copy_of("b1", "qwen"))
    moved["sequence"][1] += 1                                                    # another prompt token
    assert oc.attempt_check(moved, trained, digest)["prompt_equal"] is False
    assert oc.attempt_check(attempt("b1", "qwen", *copy_of("b1", "qwen")), trained, "0" * 64)["body_is_reference"] is False


def replayed(sure_prefix, first_difference, memorised=False):
    return {"sure_prefix": sure_prefix, "first_difference": first_difference, "memorised": memorised}


def test_an_attempt_is_compared_with_the_replay_of_its_row():
    trained, digest = sft_row("b1", "qwen"), fsc.body_digest(REFERENCES["b1"])
    leaves_at_8 = attempt("b1", "qwen", *other("b1", "qwen"), status="rejected")
    def compare(row, *replay):
        check = oc.attempt_check(row, trained, digest, replayed(*replay))
        return check["sure_prefix"], check["sure_prefix_kept"], check["as_predicted"], check["memorised"]

    assert compare(leaves_at_8, 8, 8) == (8, True, True, False)       # the attempt leaves where the replay does
    assert compare(leaves_at_8, 7, 8) == (7, True, True, False)
    assert compare(leaves_at_8, 9, 9) == (9, False, False, False)     # the attempt leaves inside the sure prefix
    assert compare(leaves_at_8, 5, 6) == (5, True, False, False)      # the attempt stays where the replay leaves
    assert compare(leaves_at_8, 11, None, True) == (11, False, False, True)
    whole = attempt("b1", "qwen", *copy_of("b1", "qwen", extra=[198]))
    assert compare(whole, 11, None, True) == (11, True, True, True)
    assert compare(whole, 4, None) == (4, True, True, False)          # each top token, one below the floor
    assert compare(whole, 4, 4) == (4, True, False, False)
    target = trained["target_tokens"]
    at_once = attempt("b1", "qwen", [999] + target[1:], "  sorry_not", status="rejected")
    assert compare(at_once, 0, 0) == (0, True, True, False)           # the attempt and the replay leave at the first token
    assert compare(at_once, 1, 1) == (1, False, False, False)
    assert "sure_prefix" not in oc.attempt_check(whole, trained, digest)


def check(item, **changes):
    return {"id": item, "status": "accepted", "reproduced": True, "body_is_reference": True, "sure_prefix": 11,
            "sure_prefix_kept": True, "memorised": True, **changes}


def test_the_attempts_with_the_fitted_adapter_have_known_answers():
    good = [check("a1"), check("a2", memorised=False, sure_prefix=6, reproduced=False, status="rejected"), check("b1")]
    assert oc.known_answer(good) == {"rows": 3, "sure_prefix_tokens": 28, "sure_prefix_lost": [], "memorised_rows": 2,
                                     "reproduced": 2, "body_is_reference": 2, "accepted": 2, "memorised_failed": []}
    faults = [check("b2"), check("a1", reproduced=False, sure_prefix_kept=False, body_is_reference=False),
              check("a2", status="timeout"), check("b1", body_is_reference=False),
              check("c1", memorised=False, sure_prefix=3, sure_prefix_kept=False, status="rejected", reproduced=False),
              check("c2", memorised=False, sure_prefix=2, status="rejected", body_is_reference=False)]
    assert oc.known_answer(faults) == {"rows": 6, "sure_prefix_tokens": 49, "sure_prefix_lost": ["a1", "c1"],
                                       "memorised_rows": 4, "reproduced": 3, "body_is_reference": 2, "accepted": 3,
                                       "memorised_failed": ["a1", "a2", "b1"]}
    assert oc.known_answer([]) == {"rows": 0, "sure_prefix_tokens": 0, "sure_prefix_lost": [], "memorised_rows": 0,
                                   "reproduced": 0, "body_is_reference": 0, "accepted": 0, "memorised_failed": []}


def test_a_failed_known_answer_gives_the_fault_label_and_too_few_memorised_rows_give_no_claim():
    def answer(rows=9, lost=(), failed=()):
        return {"memorised_rows": rows, "sure_prefix_lost": list(lost), "memorised_failed": list(failed)}

    clean, near = {"failed": []}, {"far_outside": 0, "sensitive": True}
    blind, far = {"far_outside": 0, "sensitive": False}, {"far_outside": 1, "sensitive": True}
    assert oc.label(clean, [answer(), answer()], 9, near) == "pipeline_sound"
    assert oc.label(clean, [answer(), answer()], 10, near) == "too_few_memorised_rows"
    assert oc.label(clean, [answer(9), answer(8)], 9, near) == "too_few_memorised_rows"
    assert oc.label({"failed": ["a1"]}, [answer(), answer()], 9, near) == "pipeline_fault"     # Lean rejects a reference
    assert oc.label(clean, [answer(), answer(lost=["a1"])], 9, near) == "pipeline_fault"       # a sure prefix is lost
    assert oc.label(clean, [answer(failed=["a1"]), answer()], 9, near) == "pipeline_fault"     # a memorised row fails
    assert oc.label(clean, [answer(0, lost=["a1"]), answer(0)], 9, near) == "pipeline_fault"   # a fault needs no minimum
    assert oc.label(clean, [answer(), answer()], 9, far) == "pipeline_fault"       # a saved token far outside its support
    assert oc.label(clean, [answer(), answer()], 9, {"far_outside": 3, "sensitive": False}) == "pipeline_fault"
    assert oc.label(clean, [answer(), answer()], 9, blind) == "decode_check_not_sensitive"
    assert oc.label(clean, [answer(8), answer()], 9, blind) == "decode_check_not_sensitive"    # before the row count
    assert oc.label({"failed": ["a1"]}, [answer(), answer()], 9, blind) == "pipeline_fault"    # a fault comes first


def test_the_reference_report_lists_each_reference_that_fails():
    cases = [{"id": "a1"}, {"id": "a2"}, {"id": "b1"}]
    def row(item, same=True, status="accepted"):
        return {"id": item, "body_is_reference": same, "verdict": {"status": status}}

    assert oc.references_report(cases, [row("a1"), row("a2"), row("b1")]) == {
        "rows": 3, "body_is_reference": 3, "verdicts": {"accepted": 3}, "failed": []}
    assert oc.references_report(cases, [row("a1", status="timeout"), row("a2", same=False), row("b1")]) == {
        "rows": 3, "body_is_reference": 2, "verdicts": {"timeout": 1, "accepted": 2}, "failed": ["a1", "a2"]}
    with pytest.raises(ValueError):          # a reference row is missing
        oc.references_report(cases, [row("a1"), row("a2")])
    with pytest.raises(ValueError):
        oc.references_report(cases, [row("a2"), row("a1"), row("b1")])


def test_the_replay_report_weights_the_loss_by_the_target_tokens():
    rows = [{"band": "short", "target_tokens": 10, "top1_equal": 10, "sure_prefix": 10, "mean_loss": 0.1, "memorised": True},
            {"band": "long", "target_tokens": 30, "top1_equal": 27, "sure_prefix": 4, "mean_loss": 0.5, "memorised": False}]
    assert oc.replay_report(rows) == {"rows": 2, "memorised": 1, "memorised_by_band": {"short": 1}, "top1_equal": 37,
                                      "target_tokens": 40, "sure_prefix_tokens": 14, "mean_loss": pytest.approx(0.4),
                                      "mean_row_loss": pytest.approx(0.3)}


def test_the_pass_losses_use_whole_passes():
    records = [{"loss": value} for value in (4.0, 2.0, 1.0, 0.5, 0.1, 0.3)]
    assert oc.pass_losses(records, 2) == {"passes": 3, "first_pass_mean_loss": 3.0,
                                         "last_pass_mean_loss": pytest.approx(0.2)}
    assert oc.pass_losses(records, 3)["first_pass_mean_loss"] == pytest.approx(7 / 3)
    for part, steps in ((records[:5], 2), ([], 2)):
        with pytest.raises(ValueError):
            oc.pass_losses(part, steps)


def test_the_saved_attempts_are_read_in_the_order_of_the_cases(tmp_path):
    path = tmp_path / "attempts.jsonl"
    rows = [{"id": "b1", "seed": 7013, "n": 1}, {"id": "a1", "seed": 7027, "n": 2}, {"id": "a1", "seed": 7013, "n": 3},
            {"id": "z9", "seed": 7013, "n": 4}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert [row["n"] for row in oc.ordered_rows(path, [{"id": "a1"}, {"id": "b1"}], 7013, "x")] == [3, 1]
    with pytest.raises(ValueError):          # b1 has no attempt with this seed
        oc.ordered_rows(path, [{"id": "a1"}, {"id": "b1"}], 7027, "x")


def install_stubs(monkeypatch, schedules):
    """Replace the GPU code by stubs: the SFT fit, the base models, the verifier and the episode."""
    class Network:
        def to(self, device):
            return self

        def named_modules(self):
            return [("model.language_model.layers.0.q_proj", Linear()), ("model.language_model.layers.0.mlp", Linear())]

    class Linear:
        pass

    class Qwen:
        @staticmethod
        def from_pretrained(name, **options):
            assert name == grader_pilot.ACTOR and options["revision"] == "rev"
            return Network()

    class Base:
        def __init__(self, *arguments, adapter=None):
            self.model = types.SimpleNamespace(named_modules=lambda: [("layers.0.self_attn.q_proj", Linear())])
            self.adapter, self.closed = adapter, False

        def close(self):
            self.closed = True

    def fit_adapter(run, config, revision, network, targets, rows, receipt):
        assert targets and all(name.endswith("q_proj") for name in targets)
        schedules[run.parent.name] = [row["id"] for row in rows]
        steps = len(rows) // config["grad_accum"]
        (run / "sft-loss.jsonl").write_text("".join(json.dumps({"step": step, "loss": 1 / step}) + "\n"
                                                    for step in range(1, steps + 1)))
        (run / "adapter").mkdir()
        (run / "adapter/adapter_model.safetensors").write_bytes(run.parent.name.encode())
        save(run / "sft-summary.json", {"rows": len(rows), "optimizer_steps": steps, "seconds": 2.5,
                                       "sft_input_sha256": receipt["sha256"]})

    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(manual_seed=lambda seed: None, bfloat16="bf16",
                                                                    nn=types.SimpleNamespace(Linear=Linear)))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(Qwen3_5ForConditionalGeneration=Qwen))
    monkeypatch.setitem(sys.modules, "ouro_dev", types.SimpleNamespace(OuroGenerator=Base))
    monkeypatch.setitem(sys.modules, "verify", types.SimpleNamespace(Verifier=Verifier))
    monkeypatch.setitem(sys.modules, "student_policy_rl", types.SimpleNamespace(FENCE=FENCE, episode=episode))
    monkeypatch.setattr(whole_proof_sft, "fit_adapter", fit_adapter)
    monkeypatch.setattr(oc, "ouro_source", lambda root: ("source", {"revision": "ouro-rev"}, Tokenizer("ouro")))
    monkeypatch.setattr(oc, "student_tokenizer", lambda root, model, protocol: Tokenizer(model))


def leaves_three_before_the_end(target, at=None):
    """A replay that ranks another token first at one position: three tokens before the end, or at the given one."""
    at = len(target) - 3 if at is None else at
    return target[:at] + [999] + target[at + 1:], [SURE] * at + [LOW] + [SURE] * (len(target) - at - 1)


def test_a_dry_run_gives_the_registered_labels(tmp_path, monkeypatch, capsys):
    config, run = workspace(tmp_path)
    schedules = {}
    install_stubs(monkeypatch, schedules)
    # The saved Qwen attempts of the screen adapter: six theorems, and one accepted proof that is not the reference.
    saved = tmp_path / "controls/qwen/in_sample_greedy/attempts.jsonl"
    with Verifier() as verifier:
        for item in REFERENCES:
            entry = {"id": item, "group": f"g-{item}", "statement": ": True", "prefix": ""}
            row = fsc.support_width(episode(Actor("qwen", {item: other(item, "qwen")}), verifier, entry, 7013,
                                            {"top_k": 1, "suffix_tokens": 4096}), True)
            if item == "a2":
                row["verdict"]["status"] = "accepted"
            grader_pilot.write_row(saved, row)
    config["screen_rows"] = {"qwen": {"path": "controls/qwen/in_sample_greedy/attempts.jsonl",
                                      "sha256": digest_file(saved)}}
    # Fitted adapters. Qwen: three memorised rows, each with the known answers. The replay of row b2 leaves the target
    # three tokens before the end, and its attempts leave the target at the same position.
    # Ouro: three memorised rows. The greedy attempt on row a2 gives the reference and Lean reaches its time limit.
    # The attempts on row b1 leave the target. Row b2 holds the top token at each position, with the last probability
    # below the floor: not memorised, and its attempts copy the target.
    fitted = {"qwen": {"a1": copy_of("a1", "qwen", [198, 6]), "a2": copy_of("a2", "qwen", [198, 6]),
                       "b1": copy_of("b1", "qwen", [198, 6]), "b2": other("b2", "qwen")},
              "ouro": {"a1": copy_of("a1", "ouro"), "a2": copy_of("a2", "ouro"), "b1": other("b1", "ouro"),
                       "b2": copy_of("b2", "ouro")}}
    loaded = []

    def load_fitted(root, run, model, protocol):
        assert (run / model / "fit/adapter/adapter_model.safetensors").read_bytes() == model.encode()
        loaded.append(Actor(model, fitted[model]))
        return {"adapter_sha256": "f" * 64}, loaded[-1]

    def load_screen(root, model, protocol, screen):
        assert screen is protocol["fresh_train_screen"]
        loaded.append(Actor(model, {item: other(item, model) for item in REFERENCES}, network=f"{model}-screen"))
        return {"adapter_sha256": "5" * 64}, loaded[-1]

    def forward_row(network, row):
        target = row["target_tokens"]
        if network.endswith("-screen"):      # the screen adapters leave each target where their attempts leave it,
            return leaves_three_before_the_end(target, 2 if (network, row["id"]) == ("qwen-screen", "b1") else None)
        if (network, row["id"]) == ("qwen", "b2"):
            return leaves_three_before_the_end(target)
        if (network, row["id"]) == ("ouro", "b2"):
            return target, [SURE] * (len(target) - 1) + [math.log(0.6)]
        return target, [SURE] * len(target)

    def decode_row(network, row, limits):
        """The pass without cache keeps the saved token at each position, with two exceptions: a near tie in row a1
        of the Qwen screen adapter, and a token far below the support in row b2 of the Ouro screen adapter."""
        assert limits["top_k"] == 1 and limits["temperature"] == 0.65 and network.endswith("-screen")
        tokens = [row["sequence"][position] for position in row["sampled_positions"]]
        supports, gaps = [[token] for token in tokens], [0.0] * len(tokens)
        if (network, row["id"]) == ("qwen-screen", "a1"):
            supports[1], gaps[1] = [0], 0.25
        if (network, row["id"]) == ("ouro-screen", "b2"):
            supports[-1], gaps[-1] = [0], 2.5
        return supports, gaps

    monkeypatch.setattr(oc, "load_fitted", load_fitted)
    monkeypatch.setattr(oc, "forward_row", forward_row)      # the stub actor gives the name of its network as its model
    monkeypatch.setattr(oc, "decode_row", decode_row)
    monkeypatch.setattr(fts, "load_student", load_screen)
    assert oc.arm_path(tmp_path, run, "qwen", "greedy", "screen", config) == saved      # the registered saved rows
    assert oc.arm_path(tmp_path, run, "qwen", "sampled", "screen", config) == run / "qwen/sampled-screen/attempts.jsonl"
    assert oc.arm_path(tmp_path, run, "ouro", "greedy", "screen", config) == run / "ouro/greedy-screen/attempts.jsonl"
    # The stages before the fit, in the order of the job files. They need no fitted adapter.
    for model in fts.MODELS:
        oc.references(tmp_path, run, model, PROTOCOL, config)
        oc.replay(tmp_path, run, model, "screen", PROTOCOL, config)
    oc.sample(tmp_path, run, "ouro", "screen", "greedy", PROTOCOL, config)
    for model in fts.MODELS:
        oc.decode(tmp_path, run, model, "screen", "greedy", PROTOCOL, config)
    early = oc.recount(tmp_path, run, PROTOCOL, config)["students"]
    assert all(set(early[model]) == {"references", "replay_screen", "greedy_screen", "decode_greedy_screen"}
               for model in fts.MODELS)
    for model in fts.MODELS:
        oc.fit(tmp_path, run, model, PROTOCOL, config)
        oc.replay(tmp_path, run, model, "fitted", PROTOCOL, config)
        Verifier.slow = {"a2"} if model == "ouro" else set()
        oc.sample(tmp_path, run, model, "fitted", "greedy", PROTOCOL, config)
        Verifier.slow = set()
    assert "label" not in oc.recount(tmp_path, run, PROTOCOL, config)["students"]["qwen"]      # no sampled attempts yet
    for model in fts.MODELS:
        oc.sample(tmp_path, run, model, "fitted", "sampled", PROTOCOL, config)
    assert all(actor.closed for actor in loaded) and len(loaded) == 11  # 4 replays, 2 decode checks, 5 arms
    order = sorted(["a1", "a2", "b1", "b2"], key=lambda item: seed_order(6, item))
    assert schedules == {"qwen": order * 3, "ouro": order * 3}                   # three passes in one fixed order
    assert order != sorted(order, key=lambda item: seed_order(5, item))
    for adapter in oc.ADAPTERS:                                                  # each replay has the row order of the fit
        assert [row["id"] for row in grader_pilot.read_rows(run / f"qwen/replay-{adapter}.jsonl")] == order
    for again in (lambda: oc.fit(tmp_path, run, "qwen", PROTOCOL, config),
                  lambda: oc.references(tmp_path, run, "qwen", PROTOCOL, config),
                  lambda: oc.replay(tmp_path, run, "qwen", "screen", PROTOCOL, config),
                  lambda: oc.decode(tmp_path, run, "qwen", "screen", "greedy", PROTOCOL, config),
                  lambda: oc.sample(tmp_path, run, "qwen", "fitted", "sampled", PROTOCOL, config)):
        with pytest.raises(FileExistsError):     # one writer for each output
            again()
    greedy_rows = grader_pilot.read_rows(run / "qwen/greedy-fitted/attempts.jsonl")
    sampled_rows = grader_pilot.read_rows(run / "qwen/sampled-fitted/attempts.jsonl")
    assert all(row["sampling_seed"] == row["seed"] == 7013 and row["widest_support"] == 1 for row in greedy_rows)
    assert all(row["sampling_seed"] == fsc.sampling_seed(7013, row["id"]) and row["widest_support"] == 2
               for row in sampled_rows)
    assert json.loads((run / "qwen/sampled-fitted/run-config.json").read_text())["limits"]["top_k"] == 50
    assert json.loads((run / "qwen/greedy-fitted/run-config.json").read_text())["limits"]["top_k"] == 1
    capsys.readouterr()
    report = oc.recount(tmp_path, run, PROTOCOL, config)
    assert report["sub_panel"] == {"groups": 4, "ids": ["a1", "a2", "b1", "b2"]}
    qwen, ouro = report["students"]["qwen"], report["students"]["ouro"]
    assert qwen["references"] == ouro["references"] == {"rows": 4, "body_is_reference": 4, "verdicts": {"accepted": 4},
                                                        "failed": []}
    assert qwen["fit"] == {"rows": 4, "optimizer_steps": 6, "seconds": 2.5, "passes": 3,
                           "first_pass_mean_loss": pytest.approx(0.75), "last_pass_mean_loss": pytest.approx(11 / 60)}
    assert qwen["replay_fitted"] == {"rows": 4, "memorised": 3, "memorised_by_band": {"short": 2, "long": 1},
                                     "top1_equal": 43, "target_tokens": 44, "sure_prefix_tokens": 41,
                                     "mean_loss": pytest.approx(-(43 * SURE + LOW) / 44),
                                     "mean_row_loss": pytest.approx(-(43 * SURE + LOW) / 44)}
    assert qwen["replay_screen"] == {"rows": 4, "memorised": 0, "memorised_by_band": {}, "top1_equal": 40,
                                     "target_tokens": 44, "sure_prefix_tokens": 26,
                                     "mean_loss": pytest.approx(-(40 * SURE + 4 * LOW) / 44),
                                     "mean_row_loss": pytest.approx(-(40 * SURE + 4 * LOW) / 44)}
    attempts = {"attempts": 4, "verdicts": {"accepted": 3, "rejected": 1}, "proof_caps": 0, "prompt_equal": 4,
                "reproduced": 3, "body_is_reference": 3, "reference_not_accepted": 0, "tokens_after_target": {"2": 3},
                "bands": {"short": {"attempts": 2, "accepted": 2, "reproduced": 2},
                          "long": {"attempts": 2, "accepted": 1, "reproduced": 1}}}
    assert qwen["greedy_fitted"] == {**attempts, "not_as_predicted": []} and qwen["sampled_fitted"] == attempts
    answer = {"rows": 4, "sure_prefix_tokens": 41, "sure_prefix_lost": [], "memorised_rows": 3, "reproduced": 3,
              "body_is_reference": 3, "accepted": 3, "memorised_failed": []}
    assert qwen["known_answer_greedy"] == qwen["known_answer_sampled"] == answer
    assert qwen["label"] == "pipeline_sound"
    assert qwen["greedy_screen"]["verdicts"] == {"rejected": 3, "accepted": 1} and qwen["greedy_screen"]["reproduced"] == 0
    assert qwen["greedy_screen"]["not_as_predicted"] == ["b1"]       # the replay of b1 leaves the target earlier
    decoded = {"rows": 4, "sampled_tokens": 28, "control_pairs": 20, "control_outside": 20, "control_share": 1.0,
               "sensitive": True}
    assert qwen["decode_greedy_screen"] == {**decoded, "outside": 1, "far_outside": 0, "rows_with_far_outside": [],
                                            "largest_gap": 0.25, "by_thousand": {"0": {"tokens": 28, "outside": 1}}}
    assert ouro["decode_greedy_screen"] == {
        **decoded, "outside": 1, "far_outside": 1, "rows_with_far_outside": ["b2"], "largest_gap": 2.5,
        "by_thousand": {"0": {"tokens": 28, "outside": 1, "far_outside": 1}}}
    assert ouro["replay_fitted"]["memorised"] == 3 and ouro["replay_fitted"]["sure_prefix_tokens"] == 47
    assert ouro["replay_fitted"]["top1_equal"] == ouro["replay_fitted"]["target_tokens"] == 48
    assert (ouro["replay_screen"]["top1_equal"], ouro["replay_screen"]["sure_prefix_tokens"]) == (44, 36)
    assert ouro["greedy_fitted"]["verdicts"] == {"accepted": 2, "timeout": 1, "rejected": 1}
    assert ouro["greedy_fitted"]["reference_not_accepted"] == 1 and ouro["greedy_fitted"]["tokens_after_target"] == {"0": 3}
    assert ouro["greedy_fitted"]["not_as_predicted"] == ["b1"]
    assert ouro["known_answer_greedy"] == {"rows": 4, "sure_prefix_tokens": 47, "sure_prefix_lost": ["b1"],
                                           "memorised_rows": 3, "reproduced": 2, "body_is_reference": 2, "accepted": 1,
                                           "memorised_failed": ["a2", "b1"]}
    assert ouro["sampled_fitted"]["verdicts"] == {"accepted": 3, "rejected": 1} and "not_as_predicted" not in ouro["sampled_fitted"]
    assert ouro["known_answer_sampled"] == {"rows": 4, "sure_prefix_tokens": 47, "sure_prefix_lost": ["b1"],
                                            "memorised_rows": 3, "reproduced": 2, "body_is_reference": 2, "accepted": 2,
                                            "memorised_failed": ["b1"]}
    assert ouro["label"] == "pipeline_fault"
    assert ouro["greedy_screen"]["verdicts"] == {"rejected": 4} and ouro["greedy_screen"]["not_as_predicted"] == []
    few = oc.recount(tmp_path, run, PROTOCOL, {**config, "minimum_memorised_rows": 4})["students"]
    assert (few["qwen"]["label"], few["ouro"]["label"]) == ("too_few_memorised_rows", "pipeline_fault")
    deaf = oc.recount(tmp_path, run, PROTOCOL, {**config, "decode_control_floor": 1.01})["students"]
    assert (deaf["qwen"]["label"], deaf["ouro"]["label"]) == ("decode_check_not_sensitive", "pipeline_fault")
    path = run / "qwen/decode-greedy-screen.jsonl"
    whole = path.read_text()
    path.write_text(whole.replace('"far_outside": 0', '"far_outside": 1', 1))
    assert oc.recount(tmp_path, run, PROTOCOL, config)["students"]["qwen"]["label"] == "pipeline_fault"
    path.write_text("".join(whole.splitlines(keepends=True)[:-1]))
    with pytest.raises(ValueError):          # a decode row is missing
        oc.recount(tmp_path, run, PROTOCOL, config)
    path.unlink()
    assert "label" not in oc.recount(tmp_path, run, PROTOCOL, config)["students"]["qwen"]      # no decode check, no label
    path.write_text(whole)
    with pytest.raises(ValueError):          # the saved rows are not the rows of this sub-panel
        oc.recount(tmp_path, run, PROTOCOL, {**config, "theorems_per_cell": 1})
    with pytest.raises(ValueError):          # the saved screen-adapter attempts changed after the registration
        oc.recount(tmp_path, run, PROTOCOL, {**config, "screen_rows": {"qwen": {**config["screen_rows"]["qwen"],
                                                                                 "sha256": "0" * 64}}})
    for adapter in oc.ADAPTERS:
        path = run / f"qwen/replay-{adapter}.jsonl"
        whole = path.read_text()
        path.write_text("".join(whole.splitlines(keepends=True)[:-1]))
        with pytest.raises(ValueError):      # a replay row is missing
            oc.recount(tmp_path, run, PROTOCOL, config)
        path.write_text(whole)
    assert oc.recount(tmp_path, run, PROTOCOL, config) == report
    (run / "ouro/references").rename(run / "ouro/references-away")
    without = oc.recount(tmp_path, run, PROTOCOL, config)["students"]["ouro"]
    assert "label" not in without and "references" not in without         # no label without the first known answer
    assert without["known_answer_greedy"] == ouro["known_answer_greedy"]
    (run / "ouro/references-away").rename(run / "ouro/references")
    path = run / "qwen/fit/sft-train.jsonl"
    whole = path.read_text()
    path.write_text("".join(reversed(whole.splitlines(keepends=True))))
    with pytest.raises(ValueError):          # the fit had another row order than the registered order
        oc.recount(tmp_path, run, PROTOCOL, config)
    path.write_text(whole)
    assert oc.recount(tmp_path, run, PROTOCOL, config) == report
    (run / "ouro/replay-screen.jsonl").rename(run / "ouro/replay-screen.away")
    bare = oc.recount(tmp_path, run, PROTOCOL, config)["students"]["ouro"]
    assert "replay_screen" not in bare and "not_as_predicted" not in bare["greedy_screen"]
    assert bare["greedy_screen"]["verdicts"] == {"rejected": 4} and bare["label"] == "pipeline_fault"


def test_a_student_with_no_fit_reports_its_references_only(tmp_path, monkeypatch):
    config, run = workspace(tmp_path)
    install_stubs(monkeypatch, {})
    panel = json.loads((tmp_path / "controls/cases.json").read_text())
    panel["cases"][1]["reference_body_sha256"] = "0" * 64                    # the panel holds another body for a2
    (tmp_path / "controls/cases.json").write_text(json.dumps(panel))
    config["panel_sha256"] = digest_file(tmp_path / "controls/cases.json")
    Verifier.slow = {"b1"}
    try:
        oc.references(tmp_path, run, "ouro", PROTOCOL, config)
    finally:
        Verifier.slow = set()
    assert oc.recount(tmp_path, run, PROTOCOL, config)["students"] == {"ouro": {"references": {
        "rows": 4, "body_is_reference": 3, "verdicts": {"accepted": 3, "timeout": 1}, "failed": ["a2", "b1"]}}}
    saved = grader_pilot.read_rows(run / "ouro/references/verdicts.jsonl")
    assert [row["id"] for row in saved] == ["a1", "a2", "b1", "b2"] and saved[2]["verdict"]["status"] == "timeout"
    assert json.loads((run / "ouro/references/verdicts.jsonl").read_text().splitlines()[0])["band"] == "short"


def test_the_qwen_revision_is_the_revision_that_the_screen_scored(tmp_path):
    workspace(tmp_path)
    assert oc.qwen_revision(tmp_path, PROTOCOL) == "rev"
    (tmp_path / "receipts/qwen/run-config.json").write_text(json.dumps({"actor": {"actor_revision": "other"}}))
    with pytest.raises(ValueError):
        oc.qwen_revision(tmp_path, PROTOCOL)


def test_each_command_reaches_its_function(tmp_path, monkeypatch):
    calls = []
    for name in ("references", "fit", "replay", "decode", "sample"):
        monkeypatch.setattr(oc, name, lambda root, run, *rest, name=name: calls.append((name, run.name, *rest[:-2])))
    monkeypatch.setattr(oc, "recount", lambda root, run, protocol, config: calls.append(("recount", run.name)) or {})
    checker = types.SimpleNamespace(HEADER="import Mathlib\n")
    monkeypatch.setitem(sys.modules, "verify", checker)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(sys, "argv", ["overfit_check.py", "recount"])
    with pytest.raises(RuntimeError):        # outside an allocation
        oc.main()
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    lines = (["fit", "ouro"], ["replay", "ouro", "screen"], ["decode", "ouro", "fitted", "sampled"],
             ["decode", "qwen", "screen", "greedy"], ["recount"], ["references", "qwen"],
             ["sample", "qwen", "fitted", "sampled"])
    for line in lines:
        monkeypatch.setattr(sys, "argv", ["overfit_check.py", *line])
        oc.main()
        if line[0] in ("fit", "replay", "decode", "recount"):
            assert checker.HEADER == "import Mathlib\n"                      # these commands do not use Lean
    assert [call[0] for call in calls] == [line[0] for line in lines]
    assert [call[2:] for call in calls] == [("ouro",), ("ouro", "screen"), ("ouro", "fitted", "sampled"),
                                            ("qwen", "screen", "greedy"), (), ("qwen",), ("qwen", "fitted", "sampled")]
    assert len({call[1] for call in calls}) == 1                             # one run folder, from the protocol entry
    assert checker.HEADER == "import Mathlib\n" + "set_option autoImplicit false\n" * 2
    for line in (["sample", "qwen", "fitted"], ["replay", "ouro"], ["sample", "qwen", "other", "greedy"], ["fit"],
                 ["decode", "qwen", "screen"], ["decode", "qwen", "screen", "beam"]):
        monkeypatch.setattr(sys, "argv", ["overfit_check.py", *line])
        with pytest.raises(SystemExit):      # a missing or unknown argument
            oc.main()
