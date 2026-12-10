"""Laptop preview of the registered seed readout: seed_dependence() of the control script on reading copies. No model."""
import json
import sys
import types
from pathlib import Path

pilot, base = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(pilot))
sys.modules["verify"] = types.SimpleNamespace(Verifier=None)
sys.modules["student_policy_rl"] = types.SimpleNamespace(FENCE="\n\n```lean\n")
import frozen_student_controls as fsc  # noqa: E402

ARMS = (("qwen screen stage A, shared seed (job 2501)", ["screen/qwen/divisibility/stage-a.jsonl", "screen/qwen/gcd/stage-a.jsonl", "screen/qwen/congruences/stage-a.jsonl"]),
        ("qwen fresh_sampled_separate (job 2506)", ["controls/qwen-fresh_sampled_separate/attempts.jsonl"]),
        ("ouro screen GCD, shared seed (job 2504)", ["final/ouro-gcd/stage-a.jsonl"]),
        ("ouro fresh_gcd_sft_fence, shared seed (job 2507)", ["controls/ouro-fresh_gcd_sft_fence/attempts.jsonl"]))
for name, paths in ARMS:
    rows = [json.loads(line) for path in paths for line in open(base / path)]
    form = fsc.proof_form(rows)
    print(name, "| rows", len(rows))
    print("   first words (top 6):", form["first_words"].most_common(6))
    for word, entry in form["seed_dependence"].items():
        print("   ", repr(word), {k: (v if k != "fisher_two_sided_p" else float(f"{v:.3g}")) for k, v in entry.items()})
