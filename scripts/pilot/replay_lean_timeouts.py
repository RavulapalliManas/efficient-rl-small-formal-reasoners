"""Recheck frozen student proofs whose original Lean request timed out."""

from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path

from grader_pilot import read_rows, write_row
import verify
from whole_proof_sft import digest_file, save


def timeout_rows(path):
    source = path / "episodes.jsonl"
    summary = json.loads((path / "summary.json").read_text())
    observed = read_rows(source)
    if (digest_file(source) != summary["episodes_sha256"]
            or Counter(row["verdict"]["status"] for row in observed) != summary["verdicts"]
            or len({(row["id"], row["seed"]) for row in observed}) != len(observed)):
        raise ValueError("The original matched SFT rollout evidence changed")
    return [row for row in observed if row["verdict"]["status"] == "timeout"], summary["episodes_sha256"]


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    config = json.loads(Path(__file__).with_name("protocol.json").read_text())["lean_timeout_replay"]
    budgets = config["wall_seconds_per_lean_request"]
    sources = {"original": root / "train-unassisted-reward-check-expanded-20261203-a",
               "subgoal": root / "train-unassisted-reward-check-lean-subgoal-20261203-a"}
    out = root / "lean-timeout-replay-20261204-a"
    out.mkdir()
    verify.HEADER += "set_option autoImplicit false\n"
    counts = {}
    with ExitStack() as stack:
        auditors = {budget: stack.enter_context(verify.Verifier(root / "cache/lean-runtime", out / str(budget), timeout=budget))
                    for budget in budgets}
        for budget, auditor in auditors.items():
            for statement, body, expected in (("(n : ℕ) : n = n", "rfl", "accepted"),
                                              (": False", "exact True.intro", "rejected")):
                verdict = auditor.check(statement, body)
                if verdict["status"] != expected:
                    raise ValueError(f"The {budget}-second Lean verifier did not pass its proof controls")
        for arm, source in sources.items():
            counts[arm] = {}
            for model in ("qwen", "ouro"):
                path = source / model
                if not (path / "summary.json").is_file():
                    counts[arm][model] = {"state": "missing_finished_rollouts"}
                    continue
                submitted, digest = timeout_rows(path)
                statuses = {budget: Counter() for budget in budgets}
                for row in submitted:
                    for budget, auditor in auditors.items():
                        verdict = auditor.check(row["statement"], row["body"])
                        statuses[budget][verdict["status"]] += 1
                        write_row(out / "replays.jsonl", {"id": row["id"], "seed": row["seed"], "model": model, "arm": arm,
                                  "wall_seconds_per_request": budget, "original_episodes_sha256": digest, "verdict": verdict})
                counts[arm][model] = {"timed_out_originally": len(submitted), "replay_statuses": statuses,
                                      "original_episodes_sha256": digest}
    summary = {"slurm_job": os.environ["SLURM_JOB_ID"], "wall_seconds_per_request": budgets, "results": counts}
    save(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
