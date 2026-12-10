"""Known-answer checks for the fresh TRAIN screen. Run: python3 -m pytest test_fresh_train_screen.py"""

from collections import Counter
import json

import pytest

import fresh_train_screen as fts
from whole_proof_sft import save, seed_order


CONFIG = {"selection_seed": 5, "groups_per_cell": 2, "screen_limit_per_cell": 10, "stage_a_seeds": [1, 3],
          "stage_b_seeds": [11, 13, 15], "stage_b_candidates_per_shard": 2, "minimum_usable_groups": 6}
BANDS = ("short", "middle", "long")


def panel(groups=3):
    return [{"id": f"{shard}-{band}-{index}", "group": f"g-{shard}-{band}-{index}", "statement": ": True", "prefix": "",
             "concept": concept, "band": band, "solver": {"outcome": "solver_proved" if index == 0 else "solver_unsolved"}}
            for shard, concept in fts.SHARDS.items() for band in BANDS for index in range(groups)]


def sampler(table):
    """Return a fake student: `table` maps (id, seed) to a verdict status, and each other attempt is rejected."""
    def sample(case, seed):
        status = table.get((case["id"], seed), "rejected")
        return {"id": case["id"], "group": case["group"], "seed": seed, "forced_closure_positions": [],
                "verdict": {"status": status, "first_error": None if status == "accepted" else "unknown constant 'x'",
                            "lean_calls": 2},
                "proof_cap_hit": False, "thought_sampled": 10, "generation": {"suffix_token_ids": [7, 8, 9]},
                "generation_seconds": 1.5}
    return sample


QWEN = {("gcd-short-0", 1): "accepted", ("gcd-short-0", 11): "accepted",
        ("congruences-long-0", 1): "accepted", ("congruences-long-0", 3): "accepted",
        ("congruences-long-0", 11): "accepted", ("congruences-long-0", 13): "accepted",
        ("congruences-long-0", 15): "accepted",
        ("congruences-long-1", 3): "timeout", ("congruences-long-1", 11): "accepted"}
OURO = {("gcd-short-0", 3): "accepted"}


def write_run(run, cases, shards=tuple(fts.SHARDS)):
    run.mkdir()
    save(run / "cases.json", {"protocol": CONFIG, "cases": cases})
    for model, table in (("qwen", QWEN), ("ouro", OURO)):
        for shard in shards:
            out = run / model / shard
            out.mkdir(parents=True)
            part = [case for case in cases if case["concept"] == fts.SHARDS[shard]]
            fts.run_shard(out, part, CONFIG, sampler(table), log=lambda line: None)


def test_groups_in_reads_each_nesting_level():
    value = {"cases": [{"group": "a"}, {"detail": {"group": "b"}}], "group": "c", "other": [1, "group"]}
    assert set(fts.groups_in(value)) == {"a", "b", "c"}


def test_excluded_groups_needs_a_group_in_each_source(tmp_path):
    (tmp_path / "rows.jsonl").write_text('{"group": "a"}\n{"group": "b"}\n')
    (tmp_path / "cases.json").write_text('{"cases": [{"group": "b"}, {"group": "c"}]}')
    (tmp_path / "empty.json").write_text('{"cases": []}')
    excluded, receipt = fts.excluded_groups(tmp_path, ["rows.jsonl", "cases.json"])
    assert excluded == {"a", "b", "c"}
    assert [receipt[name]["groups"] for name in ("rows.jsonl", "cases.json")] == [2, 2]
    with pytest.raises(ValueError):
        fts.excluded_groups(tmp_path, ["rows.jsonl", "empty.json"])


def test_select_panel_admits_only_fresh_groups_with_an_accepted_reference():
    groups = {"e1": "old", "e2": "bad", "e3": "twin", "e4": "twin", "e5": "new", "e6": "spare"}
    problems = {item: {"id": item, "group": group, "statement": f"({item})",
                       "proofs": [{"id": f"{item}_p0", "proof": "theorem t := by\n  simp"}]}
                for item, group in groups.items()}
    pool = [{"id": item, "shortest_proof_id": f"{item}_p0", "shortest_proof_tokens": "12"} for item in groups]
    order = sorted(groups, key=lambda item: seed_order(CONFIG["selection_seed"], item))
    fresh = [item for item in order if groups[item] not in ("old", "bad")]
    expected, kept_groups = [], set()
    for item in fresh:
        if groups[item] not in kept_groups and len(expected) < 2:
            expected.append(item)
            kept_groups.add(groups[item])
    replayed, rows = [], []

    def replay(statement, proof):
        replayed.append(statement)
        return "rejected" if statement == "(e2)" else "accepted"

    cases = fts.select_panel(problems, [("Congruences", "short", pool)], {"old"}, CONFIG, replay,
                             lambda statement: {"outcome": "solver_unsolved", "tactics": {}}, rows.append)
    assert [case["id"] for case in cases] == expected
    assert len({case["group"] for case in cases}) == 2 and "(e1)" not in replayed
    assert len(rows) == len(replayed)
    assert all(case["reference_tokens"] == 12 and case["prefix"] == "" for case in cases)
    assert all(row["solver"] is None for row in rows if row["reference"] != "accepted")
    with pytest.raises(ValueError):
        fts.select_panel(problems, [("Congruences", "short", pool)], {"old"}, {**CONFIG, "screen_limit_per_cell": 1},
                         replay, lambda statement: None, rows.append)
    # Whichever of two groups is excluded, the panel must hold the other one. This does not depend on the hash order.
    pair = [entry for entry in pool if entry["id"] in ("e5", "e6")]
    for excluded, kept in (("new", "e6"), ("spare", "e5")):
        one = fts.select_panel(problems, [("Congruences", "short", pair)], {excluded}, {**CONFIG, "groups_per_cell": 1},
                               replay, lambda statement: None, rows.append)
        assert [case["id"] for case in one] == [kept]


def test_replication_plan_pairs_each_candidate_with_a_control_of_its_cell():
    cases = panel()
    plan = fts.replication_plan(cases, Counter({"gcd-short-1": 1, "gcd-long-0": 2}), limit=4)
    assert plan == {"candidates": ["gcd-short-1", "gcd-long-0"], "controls": ["gcd-short-0", "gcd-long-1"],
                    "candidates_dropped": 0, "candidates_without_control": 0}


def test_replication_plan_keeps_each_cell_when_it_drops_candidates():
    cases = panel()
    hits = Counter({"gcd-short-0": 1, "gcd-short-1": 1, "gcd-long-2": 1})
    plan = fts.replication_plan(cases, hits, limit=2)
    assert plan["candidates"] == ["gcd-short-0", "gcd-long-2"] and plan["candidates_dropped"] == 1
    assert plan["controls"] == ["gcd-short-2", "gcd-long-0"]


def test_replication_plan_reports_a_candidate_without_a_control():
    cases = [case for case in panel(groups=1) if case["concept"] == "Congruences"]
    plan = fts.replication_plan(cases, Counter({"congruences-short-0": 1}), limit=4)
    assert plan["candidates"] == ["congruences-short-0"] and plan["controls"] == []
    assert plan["candidates_without_control"] == 1


def test_stage_stops_when_lean_cannot_start(tmp_path):
    cases = panel()[:3]
    path = tmp_path / "stage-a.jsonl"
    with pytest.raises(RuntimeError):
        fts.sample_stage(path, "a", [("panel", case) for case in cases], [1, 3],
                         sampler({(cases[1]["id"], 1): "setup_error"}), lambda line: None)
    assert len(path.read_text().splitlines()) == 3


def test_failure_kind_names_the_status_or_the_first_error_head():
    assert fts.failure_kind({"status": "timeout"}) == "timeout"
    assert fts.failure_kind({"status": "rejected", "first_error": "unknown constant 'Nat.foo'"}) == "unknown constant"
    assert fts.failure_kind({"status": "rejected", "first_error": "tactic 'introN' failed, x"}) == "tactic 'introN' failed"
    assert fts.failure_kind({"status": "rejected", "first_error": None}) == "other_lean_rejection"


def test_recount_rebuilds_the_known_counts(tmp_path):
    cases = panel()
    run = tmp_path / "run"
    write_run(run, cases)
    report = fts.recount(run, CONFIG)
    assert report["groups"] == report["distinct_groups"] == 27
    assert set(report["groups_per_cell"].values()) == {3}
    qwen, ouro = report["students"]["qwen"], report["students"]["ouro"]
    assert qwen["shards_complete"] == ["gcd", "congruences", "divisibility"]
    assert qwen["stage_a"]["attempts"] == 54 and qwen["stage_a"]["verdicts"] == {"accepted": 3, "rejected": 50, "timeout": 1}
    assert qwen["cells"]["GCD and coprimality / short"] == {"groups": 3, "attempts": 6, "accepted": 1,
                                                            "groups_with_accepted": 1, "mixed_groups": 1}
    assert qwen["cells"]["Congruences / long"] == {"groups": 3, "attempts": 6, "accepted": 2,
                                                   "groups_with_accepted": 1, "mixed_groups": 0}
    assert qwen["solver_outcomes"]["solver_proved"] == {"groups": 9, "attempts": 18, "accepted": 3,
                                                        "groups_with_accepted": 2, "mixed_groups": 1}
    assert qwen["stage_a_failure_kinds"] == {"unknown constant": 50, "timeout": 1}
    assert qwen["candidates"] == ["congruences-long-0", "gcd-short-0"]
    assert qwen["controls"] == ["congruences-long-1", "gcd-short-1"]
    assert qwen["stage_b_candidates"] == {"attempts": 6, "accepted": 4}
    assert qwen["stage_b_controls"] == {"attempts": 6, "accepted": 1}
    assert qwen["usable_groups"] == ["gcd-short-0"]
    assert qwen["longest_accepted_proof_tokens"] == 3
    assert ouro["candidates"] == ["gcd-short-0"] and ouro["usable_groups"] == []
    assert ouro["stage_b_candidates"] == {"attempts": 3, "accepted": 0}
    assert report["usable_for_both_students"] == []
    json.dumps(report)


def test_recount_counts_only_complete_shards(tmp_path):
    run = tmp_path / "run"
    write_run(run, panel(), shards=("gcd",))
    report = fts.recount(run, CONFIG)
    assert report["students"]["qwen"]["shards_complete"] == ["gcd"]
    assert report["students"]["qwen"]["stage_a"]["attempts"] == 18


@pytest.mark.parametrize("damage", ["missing", "repeated", "selection"])
def test_recount_stops_on_a_changed_record(tmp_path, damage):
    run = tmp_path / "run"
    write_run(run, panel())
    stage_a = run / "qwen/gcd/stage-a.jsonl"
    lines = stage_a.read_text().splitlines(keepends=True)
    if damage == "missing":
        stage_a.write_text("".join(lines[:-1]))
    elif damage == "repeated":
        stage_a.write_text("".join(lines + lines[:1]))
    else:
        selection = run / "qwen/gcd/selection.json"
        selection.write_text(json.dumps({**json.loads(selection.read_text()), "controls": ["gcd-short-2"]}))
    with pytest.raises(ValueError):
        fts.recount(run, CONFIG)
