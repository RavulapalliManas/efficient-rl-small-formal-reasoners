"""Run the model-free parts of overfit_check.py on the reading copies of the real files. Tokenizer only. No model."""
import json
import sys
import types
from collections import Counter
from pathlib import Path

pilot, mirror, base = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(pilot))
sys.modules["verify"] = types.SimpleNamespace(Verifier=None)
sys.modules["student_policy_rl"] = types.SimpleNamespace(FENCE="\n\n```lean\n")
from tokenizers import Tokenizer  # noqa: E402

import frozen_student_controls as fsc  # noqa: E402
import overfit_check as oc  # noqa: E402


class Wrapped:
    """The two tokenizer calls that the script makes, on the tokenizer file of the student."""

    def __init__(self, path):
        self.inner = Tokenizer.from_file(str(path))

    def encode(self, text, add_special_tokens=False):
        return self.inner.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, tokens, skip_special_tokens=False):
        return self.inner.decode(tokens, skip_special_tokens=skip_special_tokens)


protocol = json.loads((pilot / "protocol.json").read_text())
config = protocol["small_subset_overfit_check"]
cases = oc.sub_panel(mirror, config)
print(json.dumps({"sub_panel": len(cases), "cells": Counter(f"{c['concept']}/{c['band']}" for c in cases)}))
for model in ("qwen", "ouro"):
    tokenizer = Wrapped(base / f"tok/{model}/tokenizer.json")
    trained = oc.sft_rows(mirror, config, model, cases)
    forced = fsc.check_forced_tokens(mirror, config["sft_rows"][model], tokenizer, config["case_prefix"][model])
    bodies = [oc.perfect_body(tokenizer, trained[case["id"]]["target_tokens"], forced["forced_token_ids"]) for case in cases]
    same = sum(fsc.body_digest(body) == case["reference_body_sha256"] for body, case in zip(bodies, cases))
    settings = oc.sft_settings(protocol, model)
    targets = [len(row["target_tokens"]) for row in trained.values()]
    whole = [len(row["prefix_tokens"]) + len(row["target_tokens"]) for row in trained.values()]
    print(json.dumps({"student": model, "rows": len(trained), "perfect_body_is_reference": same,
                      "grad_accum": settings["grad_accum"], "optimizer_steps_per_pass": len(trained) // settings["grad_accum"],
                      "whole_batches": len(trained) % settings["grad_accum"] == 0,
                      "target_tokens": sum(targets), "tokens_per_pass": sum(whole), "longest_row": max(whole),
                      "longest_target": max(targets), "context_limit": settings["train_context_tokens"],
                      "seed": settings["seed"], "learning_rate": settings["learning_rate"],
                      "lora_rank": settings["lora_rank"], "depth": settings.get("depth")}))
source = config["screen_rows"]["qwen"]
path = mirror / source["path"]
assert oc.digest_file(path) == source["sha256"]
rows = oc.ordered_rows(path, cases, config["seed"], "qwen greedy screen")
report, checks = oc.attempts_report(cases, rows, oc.sft_rows(mirror, config, "qwen", cases), None, True)
print(json.dumps({"qwen_greedy_screen": report}))
print(json.dumps({"common_prefix_sorted": sorted(check["common_prefix"] for check in checks)}))

# The parts of the decode check that need no model, on the real saved rows.
assert oc.arm_path(mirror, mirror / config["run"], "qwen", "greedy", "screen", config) == path
assert oc.arm_path(mirror, mirror / config["run"], "ouro", "greedy", "screen", config) == mirror / config["run"] / "ouro/greedy-screen/attempts.jsonl"
limits = oc.arm_limits(protocol, "greedy")
print(json.dumps({"greedy_limits": {key: limits[key] for key in ("temperature", "top_k", "top_p", "reasoning_tokens", "suffix_tokens")},
                  "sampled_limits_top_k": oc.arm_limits(protocol, "sampled")["top_k"],
                  "decode_gap_tolerance": config["decode_gap_tolerance"], "decode_control_floor": config["decode_control_floor"]}))
for model in ("qwen", "ouro"):
    order = [row["id"] for row in oc.fit_rows(mirror, config, model, protocol)]
    assert sorted(order) == sorted(case["id"] for case in cases) and len(set(order)) == 36
    print(json.dumps({"student": model, "fit_order_first_3": order[:3]}))
# A pass that agrees with each saved token: no outside token, and the control share that the real rows allow.
decoded = []
for row in rows:
    tokens = [row["sequence"][position] for position in row["sampled_positions"]]
    decoded.append({"id": row["id"], **oc.decode_summary(tokens, row["sampled_positions"], [[token] for token in tokens],
                                                          [0.0] * len(tokens), config["decode_gap_tolerance"])})
perfect = oc.decode_report(decoded, rows, config)
print(json.dumps({"perfect_pass_on_the_saved_qwen_rows": {key: perfect[key] for key in (
    "rows", "sampled_tokens", "outside", "far_outside", "control_pairs", "control_outside", "control_share", "sensitive")}}))
shares = sorted(row["control_outside"] / row["control_pairs"] for row in decoded if row["control_pairs"])
print(json.dumps({"control_share_by_row": {"min": shares[0], "median": shares[len(shares) // 2], "max": shares[-1]},
                  "thousands": list(perfect["by_thousand"]), "tokens_in_the_last_thousand": perfect["by_thousand"][list(perfect["by_thousand"])[-1]]}))
# A pass that is shifted by one position must fail the known answer.
shifted = []
for row in rows:
    tokens = [row["sequence"][position] for position in row["sampled_positions"]]
    supports = [[tokens[max(index - 1, 0)]] for index in range(len(tokens))]
    gaps = [0.0 if support == [token] else 5.0 for support, token in zip(supports, tokens)]
    shifted.append({"id": row["id"], **oc.decode_summary(tokens, row["sampled_positions"], supports, gaps, config["decode_gap_tolerance"])})
wrong = oc.decode_report(shifted, rows, config)
print(json.dumps({"shifted_pass": {key: wrong[key] for key in ("sampled_tokens", "outside", "far_outside")},
                  "rows_with_far_outside": len(wrong["rows_with_far_outside"])}))
