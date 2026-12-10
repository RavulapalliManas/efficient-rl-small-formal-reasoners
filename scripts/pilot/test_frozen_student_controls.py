"""Known-answer checks for the frozen-student controls. Run: python3 -m pytest test_frozen_student_controls.py"""

import json
import math
import sys
import types

import pytest

import fresh_train_screen as fts
import frozen_student_controls as fsc
from whole_proof_sft import digest_file, save


ARMS = {"in_sample_sampled": {"panel": "in_sample", "seeds": [1, 3], "sampling": {}},
        "in_sample_greedy": {"panel": "in_sample", "seeds": [1], "sampling": {"top_k": 1}},
        "fresh_greedy": {"panel": "fresh", "seeds": [1], "sampling": {"top_k": 1}}}
REFERENCES = {"s1": "  simp", "s2": "  omega", "s3": "  intro h\n  exact h"}
# (arm, id, seed) -> (verdict status, Lean body). Each other attempt is rejected with the body "  sorry_not".
TABLE = {("in_sample_sampled", "s1", 1): ("accepted", "  simp  "),             # the reference with white space at the line end
         ("in_sample_sampled", "s2", 1): ("accepted", "  decide"),             # accepted, not the reference
         ("in_sample_sampled", "s2", 3): ("accepted", "  omega"),              # the reference
         ("in_sample_sampled", "s3", 1): ("timeout", "  intro h\n  exact h"),  # the reference, not accepted
         ("in_sample_sampled", "s3", 3): ("rejected", "  intro h\n    exact h"),  # another indentation is another proof
         ("in_sample_greedy", "s3", 1): ("accepted", "  exact id"),
         ("fresh_greedy", "f1", 1): ("accepted", "  rfl"),
         ("fresh_gcd_sft_fence", "f1", 1): ("accepted", "\n  have h : True := trivial\n  exact h"),
         ("screen", "f1", 1): ("rejected", "intro n\nsimp"),
         ("screen", "f1", 3): ("rejected", "intros\n  omega")}
FENCE = "\n\n```lean\n"
FENCE_ARM = {"panel": "fresh", "concept": "Congruences", "seeds": [1, 3], "sampling": {}, "case_prefix": " ",
             "screen_shards": ["congruences"]}
SEPARATE_ARM = {"panel": "fresh", "seeds": [1, 3], "sampling": {}, "separate_seeds": True,
                "screen_shards": ["congruences", "divisibility"]}


class OuroLikeTokenizer:
    """Joins a newline and the space after it into one token, as the Ouro tokenizer does."""

    def encode(self, text, add_special_tokens=False):
        if text == "</think>":
            return [4]
        return {FENCE: [198, 198, 3725, 5964, 198], FENCE + " ": [198, 198, 3725, 5964, 3805]}[text]


def case(item, concept, band, solver="solver_unsolved"):
    return {"id": item, "group": f"g-{item}", "statement": ": True", "prefix": "", "concept": concept, "band": band,
            "proof_id": f"{item}_p0", "solver": {"outcome": solver}}


def draw_for(arm):
    def draw(entry, seed):
        status, body = TABLE.get((arm, entry["id"], seed), ("rejected", "  sorry_not"))
        return {"id": entry["id"], "group": entry["group"], "seed": seed, "forced_closure_positions": [], "body": body,
                "verdict": {"status": status, "first_error": None if status == "accepted" else "unknown constant 'x'",
                            "lean_calls": 2},
                "proof_cap_hit": False, "thought_sampled": 10, "generation": {"suffix_token_ids": [7, 8, 9]},
                "generation_seconds": 1.5, "widest_support": 1 if arm.endswith("greedy") else 2 + seed}
    return draw


def write_run(root, models=("qwen",), arms=tuple(ARMS)):
    fresh = [case("f1", "Congruences", "short", "solver_proved"), case("f2", "Divisibility", "long")]
    (root / "fresh").mkdir()
    save(root / "fresh/cases.json", {"cases": fresh})
    config = {"run": "run", "fresh_run": "fresh", "fresh_cases_sha256": digest_file(root / "fresh/cases.json"),
              "arms": ARMS}
    in_sample = [case("s1", "Congruences", "short", "solver_proved"), case("s2", "Congruences", "short"),
                 case("s3", "Divisibility", "long")]
    for entry in in_sample:
        entry["reference_body_sha256"] = fsc.body_digest(REFERENCES[entry["id"]])
    run = root / "run"
    run.mkdir()
    save(run / "cases.json", {"protocol": config, "cases": in_sample})
    for model in models:
        for arm in arms:
            out = run / model / arm
            out.mkdir(parents=True)
            panel = ARMS[arm]["panel"]
            fsc.run_arm(out, arm, panel, fsc.panel_cases(root, run, config, panel), ARMS[arm]["seeds"], draw_for(arm),
                        log=lambda line: None)
    return run, config


def test_body_digest_keeps_the_indentation_and_drops_line_end_space():
    assert fsc.body_digest("  simp  \n") == fsc.body_digest("  simp")
    assert fsc.body_digest("  intro h\n  exact h") == fsc.body_digest("  intro h \n  exact h\n\n")
    assert fsc.body_digest("  intro h\n  exact h") != fsc.body_digest("  intro h\n    exact h")
    assert fsc.body_digest("  simp") != fsc.body_digest(" simp")


def test_a_greedy_attempt_has_one_token_to_choose_from():
    steps = [{"ids": [4]}, {"ids": [9]}]
    assert fsc.support_width({"id": "s1", "supports": list(steps)}, True) == {"id": "s1", "widest_support": 1}
    assert fsc.support_width({"supports": steps + [{"ids": [1, 2, 3]}, {"ids": [5]}]}, False) == {"widest_support": 3}
    with pytest.raises(RuntimeError):
        fsc.support_width({"supports": steps + [{"ids": [1, 2]}]}, True)


def test_the_forced_tokens_must_follow_the_delimiter_in_each_sft_row():
    rows = [{"target_tokens": [9, 4, 198, 198, 3725, 5964, 3805, 61]},
            {"target_tokens": [8, 8, 4, 198, 198, 3725, 5964, 3805, 62, 4, 198]},   # the first delimiter counts
            {"target_tokens": [7, 4, 198, 198, 3725, 5964, 198, 63]}]               # a bare newline after the fence
    assert fsc.rows_with_forced_tokens(rows, 4, [198, 198, 3725, 5964, 3805]) == 2
    assert fsc.rows_with_forced_tokens(rows, 4, [198, 198, 3725, 5964, 198]) == 1
    assert fsc.rows_with_forced_tokens(rows, 4, [198, 198, 3725, 5964]) == 3
    assert fsc.rows_with_forced_tokens(rows[:1], 4, [198, 198, 3725, 5964, 3805, 61, 0]) == 0   # past the end of the row


def test_an_arm_stops_if_its_forced_tokens_differ_from_the_sft_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "student_policy_rl", types.SimpleNamespace(FENCE=FENCE))
    rows = [{"target_tokens": [9, 4, 198, 198, 3725, 5964, 3805, 60 + i]} for i in range(3)]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    source = {"path": "rows.jsonl", "sha256": digest_file(tmp_path / "rows.jsonl")}
    check = fsc.check_forced_tokens(tmp_path, source, OuroLikeTokenizer(), " ")
    assert check == {"forced_token_ids": [198, 198, 3725, 5964, 3805], "sft_rows": 3, "sft_rows_with_forced_tokens": 3}
    assert json.loads(capsys.readouterr().out) == {"fence_check": check}
    with pytest.raises(RuntimeError):         # the fence alone ends with a token that no SFT row holds there
        fsc.check_forced_tokens(tmp_path, source, OuroLikeTokenizer(), "")
    assert json.loads(capsys.readouterr().out)["fence_check"]["sft_rows_with_forced_tokens"] == 0
    with pytest.raises(ValueError):
        fsc.check_forced_tokens(tmp_path, {**source, "sha256": "0" * 64}, OuroLikeTokenizer(), " ")
    rows[1]["target_tokens"][6] = 198         # one SFT row of three holds another token after the fence
    (tmp_path / "mixed.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(RuntimeError):
        fsc.check_forced_tokens(tmp_path, {"path": "mixed.jsonl", "sha256": digest_file(tmp_path / "mixed.jsonl")},
                                OuroLikeTokenizer(), " ")
    assert json.loads(capsys.readouterr().out)["fence_check"]["sft_rows_with_forced_tokens"] == 2


def test_proof_form_reads_the_first_proof_line():
    rows = [{"body": "\n  have h : 1 = 1 := rfl\n  exact h"}, {"body": "intro n\n  simp"}, {"body": "  intro n"}, {"body": ""},
            {"body": "    omega   \n"}]         # the white space at the line end is not a part of the column
    rows = [{**row, "seed": 1} for row in rows]
    assert fsc.proof_form(rows) == {"first_line_columns": {"2": 2, "0": 2, "4": 1},
                                    "first_words": {"have": 1, "intro": 2, "": 1, "omega": 1}, "seed_dependence": {}}


def test_separate_seeds_give_each_attempt_its_own_streams():
    seeds = {(seed, item): fsc.sampling_seed(seed, item) for seed in (7013, 7027) for item in ("c1", "c2", "c12")}
    streams = [value + offset for value in seeds.values() for offset in (0, 1)]    # the thought stream, the proof stream
    assert len(set(streams)) == len(streams) and all(value % 2 == 0 for value in seeds.values())
    assert all(0 <= value < 2 ** 63 for value in seeds.values())
    assert seeds[(7013, "c1")] == 68272943548475004 and seeds[(7027, "c1")] == 49677016729763820   # stable between runs


def test_an_attempt_keeps_the_registered_seed_and_the_sampling_seed():
    used = []

    def run_episode(entry, stream):
        used.append(stream)
        return {"id": entry["id"], "seed": stream}

    shared = fsc.seeded_attempt(run_episode, {"id": "c1"}, 7013, False)
    separate = fsc.seeded_attempt(run_episode, {"id": "c1"}, 7013, True)
    other = fsc.seeded_attempt(run_episode, {"id": "c2"}, 7013, True)
    assert used == [7013, fsc.sampling_seed(7013, "c1"), fsc.sampling_seed(7013, "c2")] and used[1] != used[2]
    assert shared == {"id": "c1", "seed": 7013, "sampling_seed": 7013}
    assert separate == {"id": "c1", "seed": 7013, "sampling_seed": used[1]}
    assert other == {"id": "c2", "seed": 7013, "sampling_seed": used[2]}


def test_the_fisher_test_gives_known_answers():
    assert fsc.fisher_two_sided(3, 1, 1, 3) == pytest.approx(34 / 70)                 # the tea table: 16 + 16 + 1 + 1 of 70
    assert fsc.fisher_two_sided(5, 5, 5, 5) == 1.0
    assert fsc.fisher_two_sided(10, 0, 0, 10) == pytest.approx(2 / math.comb(20, 10))
    assert fsc.fisher_two_sided(0, 7, 4, 3) == pytest.approx(35 / 1001 + 35 / 1001)    # this table and the far table
    assert fsc.fisher_two_sided(10, 206, 178, 38) == pytest.approx(2.71741e-68, rel=1e-4)   # the screen, checked with SciPy
    assert fsc.fisher_two_sided(12, 204, 9, 207) == pytest.approx(0.655566, rel=1e-5)


def test_seed_dependence_counts_the_check_words_by_seed():
    rows = ([{"seed": 1, "body": "  have h : True := trivial"}] * 9 + [{"seed": 1, "body": "  cases' h with a b"}]
            + [{"seed": 3, "body": "\n  cases' h with a b"}] * 9 + [{"seed": 3, "body": "  have x := 1"}])
    rows = [{**row, "sampling_seed": 100 + index} for index, row in enumerate(rows)]   # the registered seed makes the groups
    report = fsc.seed_dependence(rows)
    assert report == {"cases'": {"1": 1, "3": 9, "fisher_two_sided_p": pytest.approx(202 / 184756)},
                      "have": {"1": 9, "3": 1, "fisher_two_sided_p": pytest.approx(202 / 184756)}}
    assert fsc.proof_form(rows)["seed_dependence"] == report
    assert fsc.seed_dependence(rows[:10]) == {}                                        # one seed: no comparison
    even = fsc.seed_dependence(rows[:10] + [{**row, "seed": 3} for row in rows[:10]]
                               + [{"seed": 3, "body": "  cases x"}, {"seed": 1, "body": "  haveI : Fact True := ⟨trivial⟩"}])
    assert even["cases'"] == {"1": 1, "3": 1, "fisher_two_sided_p": 1.0}               # cases is not cases'
    assert even["have"] == {"1": 9, "3": 9, "fisher_two_sided_p": 1.0}                 # haveI is not have


def test_bound_rows_needs_the_registered_file_and_each_receipt(tmp_path):
    (tmp_path / "rows.jsonl").write_text('{"id": "s1"}\n{"id": "s2"}\n')
    digest = digest_file(tmp_path / "rows.jsonl")
    (tmp_path / "summary.json").write_text(json.dumps({"sft_input_sha256": digest}))
    (tmp_path / "other.json").write_text(json.dumps({"qwen_rows_sha256": "0" * 64}))
    config = {"in_sample_source": "rows.jsonl", "in_sample_sha256": digest,
              "in_sample_receipts": {"summary.json": "sft_input_sha256"}}
    assert [row["id"] for row in fsc.bound_rows(tmp_path, config)] == ["s1", "s2"]
    with pytest.raises(ValueError):           # no receipt to check: only the file digest can stop this
        fsc.bound_rows(tmp_path, {**config, "in_sample_sha256": "0" * 64, "in_sample_receipts": {}})
    with pytest.raises(ValueError):
        fsc.bound_rows(tmp_path, {**config, "in_sample_receipts": {"summary.json": "sft_input_sha256",
                                                                   "other.json": "qwen_rows_sha256"}})


def test_the_in_sample_panel_holds_only_theorems_of_the_sft_set():
    groups = {"t1": "a", "t2": "b", "u1": "c", "u2": "d"}
    problems = {item: {"id": item, "group": group, "statement": f"({item})",
                       "proofs": [{"id": f"{item}_p0", "proof": "theorem t := by\n  simp"},
                                  {"id": f"{item}_p1", "proof": "theorem t := by\n  omega"}]}
                for item, group in groups.items()}
    pool = [{"id": item, "shortest_proof_id": f"{item}_p1", "shortest_proof_tokens": "3"} for item in groups]
    cells = fsc.in_sample_cells([("Congruences", "short", pool), ("Divisibility", "long", [])], {"t1", "t2"})
    assert [(concept, band, sorted(entry["id"] for entry in members)) for concept, band, members in cells] == [
        ("Congruences", "short", ["t1", "t2"]), ("Divisibility", "long", [])]
    config = {"selection_seed": 5, "groups_per_cell": 2, "screen_limit_per_cell": 4}
    cases = fts.select_panel(problems, cells[:1], set(), config, lambda statement, proof: "accepted",
                             lambda statement: {"outcome": "solver_unsolved", "tactics": {}}, lambda row: None)
    assert sorted(entry["id"] for entry in cases) == ["t1", "t2"]
    with pytest.raises(ValueError):           # two SFT theorems cannot fill a cell of three
        fts.select_panel(problems, cells[:1], set(), {**config, "groups_per_cell": 3},
                         lambda statement, proof: "accepted", lambda statement: None, lambda row: None)
    def body(proof):
        return proof.split(":= by\n")[1]

    fsc.add_reference_digests(cases, problems, body, {"t1": {"proof_id": "t1_p1"}, "t2": {"proof_id": "t2_p1"}})
    assert all(entry["reference_body_sha256"] == fsc.body_digest("  omega") for entry in cases)
    with pytest.raises(ValueError):           # SFT used another stored proof of t2
        fsc.add_reference_digests(cases, problems, body, {"t1": {"proof_id": "t1_p1"}, "t2": {"proof_id": "t2_p0"}})


def test_panel_cases_stops_on_a_changed_panel(tmp_path):
    run, config = write_run(tmp_path, arms=())
    assert [entry["id"] for entry in fsc.panel_cases(tmp_path, run, config, "fresh")] == ["f1", "f2"]
    assert [entry["id"] for entry in fsc.panel_cases(tmp_path, run, config, "in_sample")] == ["s1", "s2", "s3"]
    with pytest.raises(ValueError):
        fsc.panel_cases(tmp_path, run, {**config, "fresh_cases_sha256": "0" * 64}, "fresh")
    with pytest.raises(ValueError):
        fsc.panel_cases(tmp_path, run, {**config, "run": "another"}, "in_sample")


def test_recount_rebuilds_the_known_counts(tmp_path):
    run, config = write_run(tmp_path)
    report = fsc.recount(tmp_path, run, config)
    assert report["students"]["ouro"] == {}
    sampled = report["students"]["qwen"]["in_sample_sampled"]
    assert sampled["groups"] == 3 and sampled["attempts"] == 6
    assert sampled["verdicts"] == {"accepted": 3, "rejected": 2, "timeout": 1}
    assert sampled["cells"] == {
        "Congruences / short": {"groups": 2, "attempts": 4, "accepted": 3, "groups_with_accepted": 2},
        "Divisibility / long": {"groups": 1, "attempts": 2, "accepted": 0, "groups_with_accepted": 0}}
    assert sampled["solver_outcomes"]["solver_proved"] == {"groups": 1, "attempts": 2, "accepted": 1,
                                                           "groups_with_accepted": 1}
    assert sampled["groups_with_accepted"] == ["s1", "s2"]
    assert sampled["failure_kinds"] == {"unknown constant": 2, "timeout": 1}
    assert sampled["widest_support"] == 5                    # seeds 1 and 3 give 3 and 5: the report keeps the widest
    assert sampled["attempts_equal_to_reference"] == 3       # s1 seed 1, s2 seed 3, s3 seed 1
    assert sampled["equal_to_reference_not_accepted"] == 1   # s3 seed 1: a copy with a Lean timeout
    assert sampled["accepted_and_different_from_reference"] == 1
    greedy = report["students"]["qwen"]["in_sample_greedy"]
    assert greedy["attempts"] == 3 and greedy["groups_with_accepted"] == ["s3"] and greedy["widest_support"] == 1
    assert greedy["attempts_equal_to_reference"] == 0 and greedy["accepted_and_different_from_reference"] == 1
    fresh = report["students"]["qwen"]["fresh_greedy"]
    assert fresh["groups"] == 2 and fresh["attempts"] == 2 and fresh["groups_with_accepted"] == ["f1"]
    assert fresh["solver_outcomes"]["solver_proved"]["accepted"] == 1
    assert "attempts_equal_to_reference" not in fresh
    json.dumps(report)


def test_an_arm_keeps_one_concept_and_sets_its_forced_prefix(tmp_path):
    run, config = write_run(tmp_path, arms=())
    assert [(entry["id"], entry["prefix"]) for entry in fsc.arm_cases(tmp_path, run, config, FENCE_ARM)] == [("f1", " ")]
    assert [(entry["id"], entry["prefix"]) for entry in fsc.arm_cases(tmp_path, run, config, ARMS["fresh_greedy"])] == [
        ("f1", ""), ("f2", "")]
    in_sample = fsc.arm_cases(tmp_path, run, config, ARMS["in_sample_greedy"])
    assert [entry["id"] for entry in in_sample] == ["s1", "s2", "s3"] and "reference_body_sha256" in in_sample[0]
    with pytest.raises(ValueError):           # a concept name that the panel does not hold gives an arm with no case
        fsc.arm_cases(tmp_path, run, config, {**FENCE_ARM, "concept": "GCD"})


def test_recount_puts_the_screen_rows_next_to_the_fence_arm(tmp_path):
    run, config = write_run(tmp_path, arms=())
    config = {**config, "arms": {"fresh_gcd_sft_fence": FENCE_ARM}}
    cases = fsc.arm_cases(tmp_path, run, config, FENCE_ARM)
    out = run / "ouro/fresh_gcd_sft_fence"
    out.mkdir(parents=True)
    fsc.run_arm(out, "fresh_gcd_sft_fence", "fresh", cases, [1, 3], draw_for("fresh_gcd_sft_fence"), log=lambda line: None)
    screen = tmp_path / "fresh/ouro/congruences"
    screen.mkdir(parents=True)
    fts.sample_stage(screen / "stage-a.jsonl", "a", [("panel", entry) for entry in cases], [1, 3], draw_for("screen"),
                     lambda line: None)
    report = fsc.recount(tmp_path, run, config)["students"]
    assert report["qwen"] == {} and list(report["ouro"]) == ["fresh_gcd_sft_fence"]
    arm = report["ouro"]["fresh_gcd_sft_fence"]
    assert arm["groups"] == 1 and arm["attempts"] == 2 and arm["verdicts"] == {"accepted": 1, "rejected": 1}
    assert arm["first_line_columns"] == {"2": 2} and arm["first_words"] == {"have": 1, "sorry_not": 1}
    assert arm["groups_with_accepted"] == ["f1"] and arm["widest_support"] == 5
    before = arm["screen_rows"]
    assert before["groups"] == 1 and before["attempts"] == 2 and before["verdicts"] == {"rejected": 2}
    assert before["first_line_columns"] == {"0": 2} and before["first_words"] == {"intro": 1, "intros": 1}
    assert before["groups_with_accepted"] == [] and "widest_support" not in before
    json.dumps(report)
    lines = (screen / "stage-a.jsonl").read_text().splitlines(keepends=True)
    (screen / "stage-a.jsonl").write_text("".join(lines[:-1]))
    with pytest.raises(ValueError):           # the screen shard must hold each (group, seed) of the arm
        fsc.recount(tmp_path, run, config)


def test_recount_reads_each_screen_shard_of_an_arm(tmp_path):
    run, config = write_run(tmp_path, arms=())
    config = {**config, "arms": {"fresh_sampled_separate": SEPARATE_ARM}}
    cases = fsc.arm_cases(tmp_path, run, config, SEPARATE_ARM)
    out = run / "qwen/fresh_sampled_separate"
    out.mkdir(parents=True)
    fsc.run_arm(out, "fresh_sampled_separate", "fresh", cases, [1, 3], draw_for("fresh_sampled_separate"),
                log=lambda line: None)
    for shard, entry in (("congruences", cases[0]), ("divisibility", cases[1])):
        (tmp_path / "fresh/qwen" / shard).mkdir(parents=True)
        fts.sample_stage(tmp_path / "fresh/qwen" / shard / "stage-a.jsonl", "a", [("panel", entry)], [1, 3],
                         draw_for("screen"), lambda line: None)
    arm = fsc.recount(tmp_path, run, config)["students"]["qwen"]["fresh_sampled_separate"]
    assert arm["groups"] == 2 and arm["attempts"] == 4 and arm["seed_dependence"]["have"]["1"] == 0
    before = arm["screen_rows"]
    assert before["groups"] == 2 and before["attempts"] == 4 and before["first_words"] == {"intro": 1, "intros": 1, "sorry_not": 2}
    assert before["seed_dependence"]["cases'"] == {"1": 0, "3": 0, "fisher_two_sided_p": 1.0}
    one_shard = {**config, "arms": {"fresh_sampled_separate": {**SEPARATE_ARM, "screen_shards": ["congruences"]}}}
    with pytest.raises(ValueError):           # the listed shards must hold each (group, seed) of the arm
        fsc.recount(tmp_path, run, one_shard)


def test_recount_counts_only_complete_arms(tmp_path):
    run, config = write_run(tmp_path, arms=("fresh_greedy",))
    assert list(fsc.recount(tmp_path, run, config)["students"]["qwen"]) == ["fresh_greedy"]


@pytest.mark.parametrize("damage", ["missing", "repeated"])
def test_recount_stops_on_a_changed_record(tmp_path, damage):
    run, config = write_run(tmp_path)
    attempts = run / "qwen/in_sample_sampled/attempts.jsonl"
    lines = attempts.read_text().splitlines(keepends=True)
    attempts.write_text("".join(lines[:-1] if damage == "missing" else lines + lines[:1]))
    with pytest.raises(ValueError):
        fsc.recount(tmp_path, run, config)


def test_a_second_writer_cannot_reuse_an_arm_folder(tmp_path):
    run, config = write_run(tmp_path, arms=("fresh_greedy",))
    attempts = run / "qwen/fresh_greedy/attempts.jsonl"
    before = attempts.read_text()
    with pytest.raises(FileExistsError):
        fsc.run_arm(run / "qwen/fresh_greedy", "fresh_greedy", "fresh", fsc.panel_cases(tmp_path, run, config, "fresh"),
                    [3], draw_for("fresh_greedy"), log=lambda line: None)
    assert attempts.read_text() == before
