"""Replay the exact capped phase of selected expanded-SFT attempts on B200."""

import argparse
import json
import os
from pathlib import Path

from grader_pilot import ACTOR, Generator, read_rows, write_row
from qwen_capacity import check_shared_prefix
from reward_viability import open_prefix
from student_policy_rl import episode, ouro_policy
from unassisted_teacher_credit import policy_cases
import verify
from whole_proof_sft import digest_file, save


def select_proof(episodes, verifier, tokenizer, budget):
    screened = []
    for row in episodes:
        if not row["proof_cap_hit"]:
            continue
        identified = {"id": row["id"], "seed": row["seed"]}
        if row["forced_closure_positions"]:
            screened.append({**identified, "status": "forced_thinking_boundary"})
            continue
        anchor = open_prefix(row["statement"], row["body"], verifier, tokenizer, budget)
        screened.append({**identified, "status": "open_prefix" if anchor else "no_open_prefix"})
        if anchor:
            return row, screened
    return None, screened


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("qwen", "ouro"))
    parser.add_argument("--wider-ouro", action="store_true")
    args = parser.parse_args()
    model = args.model
    visible_gpu_bytes = None
    if args.wider_ouro:
        import torch

        visible_gpu_bytes = torch.cuda.get_device_properties(0).total_memory
        if model != "ouro" or visible_gpu_bytes < 32 * 1024**3:
            raise RuntimeError("The Ouro recovery requires a B200 allocation with at least 32 GiB visible memory")
    root = Path.cwd()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    config = protocol["generation_headroom_followup"]
    audit_file = root / "run-2413.expanded-cap-recount.jsonl"
    archive = root / "train-unassisted-reward-check-expanded-20261203-a"
    audit, = read_rows(audit_file)
    audit = audit["expanded_train_reward"]
    receipt, old = policy_cases(archive / model, archive / "cases.json", audit["arms"][model])
    limits = receipt["limits"]
    for phase in ("reasoning_tokens", "suffix_tokens"):
        if limits[phase] != config["baseline_tokens_per_phase"] or config["extended_tokens_in_capped_phase"] <= limits[phase]:
            raise ValueError("The archived caps or registered extension changed")

    qwen_sft = root / "sft-expanded-20261203-a"
    if model == "ouro":
        adapter = root / "ouro-sft-expanded-20261203-a/adapter"
        binding, load_actor = ouro_policy(root, protocol, adapter, qwen_sft=qwen_sft)
        if binding != receipt["actor"]:
            raise ValueError("The Ouro adapter or recurrent configuration changed")
        actor = load_actor(adapter)
    else:
        adapter = qwen_sft / "adapter"
        binding = receipt["actor"]
        if digest_file(adapter / "adapter_model.safetensors") != binding["adapter_sha256"]:
            raise ValueError("The Qwen adapter changed")
        actor = Generator(ACTOR, binding["actor_revision"], adapter=adapter)

    run_name = "train-expanded-headroom-20261203-b" if args.wider_ouro else "train-expanded-headroom-20261203-a"
    out = root / run_name / model
    out.mkdir(parents=True)
    save(out / "run-config.json", {"job": os.environ["SLURM_JOB_ID"], "protocol": config, "actor": binding,
                                  "archived_receipt": receipt, "archive_audit_sha256": digest_file(audit_file),
                                  "wider_ouro_recovery": args.wider_ouro, "visible_gpu_bytes": visible_gpu_bytes})
    verify.HEADER += "set_option autoImplicit false\n"
    result = {}
    try:
        with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
            thought = next((row for row in old if row["forced_closure_positions"]), None)
            proof, screened = select_proof(old, verifier, actor.tokenizer, limits["suffix_tokens"])
            save(out / "selection.json", {"proof_screen": screened,
                 "eligible": {phase: {"id": row["id"], "seed": row["seed"]} if row else None
                              for phase, row in (("longer_thinking", thought), ("longer_proof", proof))}})
            for phase, before, limit in (("longer_thinking", thought, "reasoning_tokens"),
                                         ("longer_proof", proof, "suffix_tokens")):
                if before is None:
                    result[phase] = {"state": "no_eligible_attempt"}
                    continue
                case = {key: before[key] for key in ("id", "group", "statement")}
                after = episode(actor, verifier, {**case, "prefix": ""}, before["seed"],
                                {**limits, limit: config["extended_tokens_in_capped_phase"]}, prompt=before["prompt"])
                check_shared_prefix(before, after, phase)
                after.pop("supports")
                write_row(out / "episodes.jsonl", {**after, "phase": phase})
                result[phase] = {"id": before["id"], "seed": before["seed"],
                                 "recorded_baseline": before["verdict"]["status"], "extended": after["verdict"]["status"],
                                 "same_first_error": before["verdict"].get("first_error") == after["verdict"].get("first_error"),
                                 "thought_tokens": [row["thought_sampled"] for row in (before, after)],
                                 "proof_tokens": [len(row["generation"]["suffix_token_ids"]) for row in (before, after)],
                                 "seconds": [row["generation_seconds"] for row in (before, after)]}
                print(json.dumps({model: {phase: result[phase]}}), flush=True)
    finally:
        actor.close()
    save(out / "summary.json", result)
    print(json.dumps({model: result}), flush=True)


if __name__ == "__main__":
    main()
