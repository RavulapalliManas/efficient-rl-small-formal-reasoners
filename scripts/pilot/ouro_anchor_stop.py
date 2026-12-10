"""Check why Ouro leaves a supplied and verified Lean proof prefix unfinished."""

from collections import Counter
import json
import os
from pathlib import Path

from grader_pilot import problem_prompt, read_rows, write_row
from student_policy_rl import episode, ouro_policy
import verify
from whole_proof_sft import digest_file, save


def unchanged_before_proof(baseline, revised):
    return (baseline["prompt"] == revised["prompt"] and baseline["context_ids"] == revised["context_ids"]
            and baseline["generation"]["prefix_token_ids"] == revised["generation"]["prefix_token_ids"])


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["ouro_anchor_stop_probe"]
    limits = {**protocol["student_policy_rl"], **protocol["ouro_policy_rl"]["replay_gate"]}
    anchor_manifest = root / limits["anchor_run"] / "anchor-manifest.json"
    archive = root / "train-ouro-rl-terminal-20261203-a/episodes.jsonl"
    source = json.loads((archive.parent / "run-config.json").read_text())
    initial = root / "ouro-sft-20261203-a/adapter"
    binding, load_actor = ouro_policy(root, protocol, initial)
    if source["actor"] != binding or digest_file(anchor_manifest) != source["anchor_manifest_sha256"]:
        raise ValueError("The Ouro closure probe does not bind to the previous policy rollouts")
    cases = {case["id"]: case for case in json.loads(anchor_manifest.read_text())["cases"]}
    archived = [r for r in read_rows(archive) if r["id"] in config["cases"]]
    closure, stop = config["observed_fence_token"], config["observed_stop_token"]
    if (len(archived) != limits["samples_per_group"] * len(config["cases"])
            or any(r["generation"]["suffix_token_ids"] != [closure, stop] for r in archived)):
        raise ValueError("The archived conditions do not uniformly show the prespecified premature closure")
    actor = load_actor(initial)
    run = root / "train-ouro-anchor-stop-20261203-a"
    try:
        if actor.tokenizer.decode([closure], skip_special_tokens=False).strip() != "```" or stop not in actor._eos_ids():
            raise ValueError("Prespecified closure tokens do not match the validated Ouro tokenizer")
        run.mkdir()
        save(run / "run-config.json", {"slurm_job": os.environ["SLURM_JOB_ID"], "protocol": config, "limits": limits,
             "adapter": binding, "archived_episodes_sha256": digest_file(archive), "anchor_manifest_sha256": digest_file(anchor_manifest)})
        results = {arm: {"verdicts": Counter(), "code_added": 0} for arm in ("original", "continuation_prompt", "first_token_mask")}
        verify.HEADER += "set_option autoImplicit false\n"
        with verify.Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            for item in config["cases"]:
                case = cases[item]
                state = verifier.state(case["statement"], case["prefix"])
                if state["status"] != "state":
                    raise ValueError(f"The archived prefix for {item} does not reproduce an open state")
                write_row(run / "open-anchors.jsonl", {"id": item, "state": state})
                for seed in config["seeds"]:
                    baseline = episode(actor, verifier, case, seed, limits)
                    prompted = episode(actor, verifier, case, seed, limits,
                                       prompt=problem_prompt(case["statement"]) + "\n" + config["continuation_instruction"])
                    masked = episode(actor, verifier, case, seed, {**limits, "first_proof_token_exclusions": [closure, stop]})
                    if not unchanged_before_proof(baseline, masked):
                        raise ValueError("The first-token condition changed the input before Lean generation")
                    generated = masked["generation"]["suffix_token_ids"]
                    if generated:
                        support = masked["supports"][masked["thought_sampled"]]["ids"]
                        if generated[0] in (closure, stop) or closure in support or stop in support:
                            raise ValueError("The first Lean-token support still contains a suppressed closure")
                    for arm, result in zip(results, (baseline, prompted, masked), strict=True):
                        verdict = result["verdict"]["status"]
                        added = result["body"].startswith(case["prefix"].rstrip()) and result["body"].rstrip() != case["prefix"].rstrip()
                        results[arm]["verdicts"][verdict] += 1
                        results[arm]["code_added"] += added
                        write_row(run / "episodes.jsonl", {"arm": arm, "code_added": added, **result})
                        print(json.dumps({"id": item, "seed": seed, "arm": arm, "code_added": added, "verdict": verdict}), flush=True)
        save(run / "summary.json", results)
    finally:
        actor.close()


if __name__ == "__main__":
    main()
