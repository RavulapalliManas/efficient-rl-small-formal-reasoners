"""Extend an actually capped Ouro attempt without changing its prefix or seed."""

import json
import os
from pathlib import Path
from collections import Counter

import torch
from transformers import AutoTokenizer

from grader_pilot import extract_body, problem_prompt, read_rows, stable_problems, verified_candidate, write_row
from ouro_dev import OuroGenerator, checkpoint
from verify import Verifier
from whole_proof_sft import digest_file, save


def eligible_phases(generation):
    return [phase for phase, hit in (("thinking_tokens_including_closure", generation["thought_boundary_forced"]),
                                    ("lean_tokens_including_eos", generation["cap"])) if hit]


def verify_prefix(before, after, phase):
    if (before["prompt"] != after["prompt"] or before["seed"] != after["seed"]
            or before["prompt_token_ids"] != after["prompt_token_ids"]):
        raise ValueError("The capacity replay changed the prompt or seed")
    boundary = before["thought_tokens"] - 1 if phase == "thinking_tokens_including_closure" else len(before["token_ids"])
    if before["token_ids"][:boundary] != after["token_ids"][:boundary]:
        raise ValueError("The replay diverged before the old capacity limit")


def repeated_proof_windows(generation, width=12):
    proof_tokens = generation["token_ids"][generation["thought_tokens"]:]
    windows = Counter(tuple(proof_tokens[i:i + width]) for i in range(len(proof_tokens) - width + 1))
    return (windows.total() - len(windows)) / windows.total() if windows else None


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    original = root / "ouro-dev-sft-20261203-a"
    path = original / "rollouts.jsonl"
    config = json.loads((Path(__file__).parent / "protocol.json").read_text())["ouro_generation_capacity"]
    baseline = json.loads((original / "run-config.json").read_text())
    adapter = root / "ouro-sft-20261203-a/adapter"
    if digest_file(adapter / "adapter_model.safetensors") != baseline["adapter_sha256"]:
        raise ValueError("The trained adapter has changed after its matched evaluation")
    source, receipt = checkpoint(root)
    if baseline["checkpoint"] != receipt or baseline["depths"] != [4]:
        raise ValueError("The model revision or recurrent depth differs from the original evaluation")
    expected = [(case["id"], case["seed"]) for case in baseline["protocol"]["examples"]]
    rows = read_rows(path)
    if [(row["id"], row["generation"]["seed"]) for row in rows] != expected or not all(row["depth"] == 4 for row in rows):
        raise ValueError("The original evaluation does not match the frozen case order")
    caps = {row["id"]: eligible_phases(row["generation"]) for row in rows}
    selected = next((row for row in rows if caps[row["id"]]), None)
    run = root / "ouro-dev-sft-capacity-20261203-a"
    run.mkdir()
    save(run / "run-config.json", {"protocol": config, "baseline": baseline, "baseline_rows_sha256": digest_file(path),
         "slurm_job": os.environ["SLURM_JOB_ID"], "capped_phases": caps, "selected": selected["id"] if selected else None})
    if selected is None:
        save(run / "summary.json", {"state": "no_capped_attempt"})
        print("No baseline attempt reached either cap", flush=True)
        return

    _, dev = stable_problems(root)
    item = selected["id"]
    statement = dev[item]["statement"]
    before = selected["generation"]
    if statement != selected["statement"] or before["prompt"] != problem_prompt(statement):
        raise ValueError("The statement or original proof-generation instructions have changed")
    limits = {key: baseline["protocol"][key] for key in ("thinking_tokens_including_closure", "lean_tokens_including_eos",
                                                       "force_lean_fence")}
    if any(config["extended_cap"] <= limits[phase] for phase in caps[item]):
        raise ValueError("The counterfactual cap must exceed the original capacity")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "left"
    torch.set_float32_matmul_precision("highest")
    actor = OuroGenerator(source, tokenizer, 4, adapter=adapter)
    results = {}
    try:
        with Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
            first = selected["verdict"]
            line = first.get("first_error_body_line")
            if line is not None and line > 0:
                original_prefix = "\n".join(selected["body"].splitlines()[:line])
                prefix_result = verifier.check(statement, original_prefix)
                save(run / "baseline-error-prefix.json", {"line": line, "prefix_verdict": prefix_result,
                     "same_error": (prefix_result.get("first_error_body_line") == line
                                    and prefix_result.get("first_error") == first.get("first_error"))})
            for phase in caps[item]:
                after, = actor.generate_whole_proofs([before["prompt"]], {**limits, phase: config["extended_cap"]}, before["seed"])
                verify_prefix(before, after, phase)
                body = extract_body(after["text"], statement)
                verdict = verified_candidate(verifier, statement, body)
                write_row(run / "rollouts.jsonl", {"id": item, "phase": phase, "generation": after, "body": body,
                          "verdict": verdict, "peak_cuda_bytes": torch.cuda.max_memory_allocated()})
                results[phase] = {"verdict": verdict["status"], "thought_tokens": after["thought_tokens"],
                                  "proof_tokens": after["proof_tokens"], "seconds": after["batch_gpu_seconds"],
                                  "repeated_12_token_window_fraction": repeated_proof_windows(after)}
                print(json.dumps({"id": item, "phase": phase, **results[phase]}), flush=True)
    finally:
        actor.close()
    save(run / "summary.json", {"state": "complete", "case": item, "baseline_status": selected["verdict"]["status"],
         "baseline_tokens": before["new_tokens"], "baseline_seconds": before["batch_gpu_seconds"],
         "baseline_repeated_12_token_window_fraction": repeated_proof_windows(before), "extensions": results})


if __name__ == "__main__":
    main()
