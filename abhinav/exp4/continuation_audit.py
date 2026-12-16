#!/usr/bin/env python3
"""Test whether previously scored moves help the frozen student complete Lean proofs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from transformers import AutoTokenizer

from rl_curriculum import MAX_TOKENS, Rollouts, TOTAL_TOKENS, TRIES, load_student
from teacher_audit import digest, teacher_bonus

SEED = 7462
HORIZON = 5
QUOTAS = {"duplicate_fact": 6, "zero_witness": 3, "other_witness": 3, "endorsed": 36}
FROZEN_PILOT = "curriculum-2397"


def duplicate_fact(record, judgment):
    quote = judgment.get("evidence") or ""
    if " : " not in quote or "⊢" in quote:
        return False
    proposition = quote.split(" : ", 1)[1]
    return any(line.split(" : ", 1)[1] == proposition
               for goal in record["before"] for line in goal.splitlines() if " : " in line)


def select(source, tok):
    def key(case):
        value = f"{SEED}:{case['problem_id']}:{case['round']}:{case['slot']}:{case['move']}"
        return hashlib.sha256(value.encode()).digest()

    pools = {name: [] for name in QUOTAS}
    files = sorted(source.glob("round-*/attempts.jsonl"))
    if len(files) != 8:
        raise RuntimeError("Expected eight completed curriculum rounds")
    for path in files:
        number = int(path.parent.name.removeprefix("round-"))
        for line in path.open():
            row = json.loads(line)
            if row["arm"] != "teacher":
                continue
            for index, action in enumerate(row["actions"], 1):
                if "teacher" not in action or action["record"]["lean_result"] != "changed":
                    continue
                record = action["record"]
                judgment = action["teacher"]["judgment"] or {}
                bonus = teacher_bonus(record, judgment)
                move = record["action"]
                if bonus and duplicate_fact(record, judgment):
                    stratum = "duplicate_fact"
                elif re.match(r"\s*use\s+0\s*$", move):
                    stratum = "zero_witness"
                elif bonus and re.match(r"\s*(?:use|refine)\b", move):
                    stratum = "other_witness"
                elif bonus:
                    stratum = "endorsed"
                else:
                    continue
                ids = tok.encode(action["generated"], add_special_tokens=False)
                if not 0 < len(ids) <= MAX_TOKENS:
                    continue
                pools[stratum].append(dict(problem_id=row["problem_id"], round=number, slot=row["slot"],
                                            move=index, stratum=stratum, header=record["theorem"],
                                            prefix=record["proof_so_far"], before=record["before"],
                                            after=record["after"], original_action=move,
                                            generated=action["generated"], judgment=judgment,
                                            original_bonus=bonus, horizon=HORIZON))
    picked, used = [], set()
    for stratum, quota in QUOTAS.items():
        start = len(picked)
        for case in sorted(pools[stratum], key=key):
            if case["problem_id"] in used:
                continue
            picked.append(case)
            used.add(case["problem_id"])
            if len(picked) - start == quota:
                break
        if len(picked) - start != quota:
            raise RuntimeError(f"Not enough distinct TRAIN cases in {stratum}")
    return sorted(picked, key=key)


class AuditRollouts(Rollouts):
    def batch(self, model, prompts, maximum, seed):
        if self.forced_ids is not None:
            ids, self.forced_ids = self.forced_ids, None
            if len(ids) > maximum:
                raise RuntimeError("Forced first move exceeds the rollout budget")
            yield from (ids for _ in prompts)
        else:
            yield from super().batch(model, prompts, maximum, seed)

    def compare(self, model, case, seed):
        self.forced_ids = self.tokenizer.encode(case["generated"], add_special_tokens=False)
        forced = self.group(model, case, seed)
        if self.forced_ids is not None:
            raise RuntimeError("Saved first move did not run")
        for attempt in forced:
            actual = attempt["actions"][0]["record"]
            if (actual["action"] != case["original_action"] or actual["lean_result"] != "changed"
                    or self.lean.key(actual["after"]) != self.lean.key(case["after"])):
                raise RuntimeError(f"Saved Lean move did not replay: {case['problem_id']}")
        return {"forced_move": forced, "student_choice": self.group(model, case, seed)}


def record_result(case, results, totals):
    passed = {}
    for arm, attempts in results.items():
        solves = [a["solved"] for a in attempts]
        passed[arm] = any(solves)
        totals[f"{arm}_pass1"] += solves[0]
        totals[f"{arm}_pass4"] += any(solves)
        totals[f"{arm}_successful_attempts"] += sum(solves)
        for attempt in attempts:
            for action in attempt["actions"]:
                action.pop("prompt_ids")
                action.pop("action_ids")
    totals["paired"] += 1
    totals["forced_only"] += passed["forced_move"] and not passed["student_choice"]
    totals["student_only"] += passed["student_choice"] and not passed["forced_move"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("project", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    source = args.project / "abhinav/exp4" / FROZEN_PILOT
    prior = json.loads((source / "inputs.json").read_text())
    base = Path(prior["student"])
    if digest(base / "model.safetensors") != prior["student_weights_sha256"]:
        raise RuntimeError("Saved SFT model hash mismatch")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    cases = select(source, tok)
    args.output.mkdir()
    (args.output / "inputs.json").write_text(json.dumps(dict(
        model=str(base), sha256=prior["student_weights_sha256"], source=str(source), seed=SEED,
        attempts=TRIES, horizon=HORIZON, action_tokens=MAX_TOKENS, total_tokens=TOTAL_TOKENS,
        cases=cases), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(event="audit_started", cases=len(cases), strata=QUOTAS)), flush=True)
    model, params = load_student(base, None)
    model.requires_grad_(False)
    del params
    runner = AuditRollouts(args.project, args.output, tok)
    totals = {name: Counter() for name in QUOTAS}
    try:
        with (args.output / "attempts.jsonl").open("x") as stream:
            for i, case in enumerate(cases, 1):
                count = totals[case["stratum"]]
                try:
                    result = runner.compare(model, case, SEED + i * 16)
                except (TimeoutError, EOFError) as error:
                    runner.reset()
                    count["censored"] += 1
                    record = dict(error=type(error).__name__)
                else:
                    record_result(case, result, count)
                    record = dict(attempts=result)
                stream.write(json.dumps(dict(problem_id=case["problem_id"], stratum=case["stratum"],
                                             original_bonus=case["original_bonus"], **record),
                                        ensure_ascii=False) + "\n")
                stream.flush()
                if i % 4 == 0:
                    print(json.dumps(dict(event="progress", processed=i, counts=totals)), flush=True)
    finally:
        runner.resources.close()
    (args.output / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(dict(event="audit_complete", counts=totals)), flush=True)


if __name__ == "__main__":
    main()
