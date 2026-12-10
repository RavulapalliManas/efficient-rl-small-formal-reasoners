"""Fit Ouro on exactly the same verified TRAIN proof examples used for Qwen."""

import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer

from grader_pilot import read_rows, stored_body, write_row
from ouro_dev import OuroGenerator, checkpoint
from whole_proof_sft import checked_sft_rows, digest_file, encode_training_example, fit_adapter, frozen_train, save


def retokenize(root, run, qwen, tokenizer, config):
    receipt = json.loads((qwen / "sft-input-receipt.json").read_text())
    data = qwen / "sft-train.jsonl"
    if digest_file(data) != receipt["sha256"]:
        raise ValueError("Qwen's paired SFT input changed")
    catalogue = root / "graph-v1/train-catalogue-v4.csv"
    expected = (root / "graph-v1/train-catalogue-v4.sha256").read_text().split()[0]
    problems, _, train_sha = frozen_train(root, catalogue, expected)
    output = run / "sft-train.jsonl"
    longest = 0
    for qwen_row in read_rows(data):
        problem = problems[qwen_row["id"]]
        if qwen_row["group"] != problem["group"]:
            raise ValueError("A paired proof is linked to a different TRAIN group")
        proof = next(item for item in problem["proofs"] if item["id"] == qwen_row["proof_id"])
        prefix, target = encode_training_example(tokenizer, problem["statement"], stored_body(proof["proof"]))
        length = len(prefix) + len(target)
        if length > config["train_context_tokens"]:
            raise ValueError(f"Paired example {problem['id']} exceeds the untruncated Ouro context ceiling: {length}")
        longest = max(longest, length)
        write_row(output, {**qwen_row, "prefix_tokens": prefix, "target_tokens": target})
    save(run / "sft-input-receipt.json", {"sha256": digest_file(output), "qwen_rows_sha256": receipt["sha256"],
         "train_digest": train_sha, "max_tokens": longest, "slurm_job": os.environ["SLURM_JOB_ID"]})


def fit_ouro(root, run, qwen, config, *, prepared=False):
    import peft

    source, receipt = checkpoint(root)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    run.mkdir(exist_ok=prepared)
    save(run / "run-config.json", {"protocol": config, "model": receipt, "peft": peft.__version__, "dtype": "float32",
          "slurm_job": os.environ["SLURM_JOB_ID"]})
    if prepared:
        binding = json.loads((run / "sft-input-receipt.json").read_text())
        if binding["qwen_rows_sha256"] != digest_file(qwen / "sft-train.jsonl"):
            raise ValueError("The prepared Ouro examples no longer match the Qwen cohort")
    else:
        retokenize(root, run, qwen, tokenizer, config)
    rows, data_binding = checked_sft_rows(run, config)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(config["seed"])
    actor = OuroGenerator(source, tokenizer, config["depth"])
    try:
        targets = [name for name, module in actor.model.named_modules() if isinstance(module, torch.nn.Linear)
                   and ".self_attn." in name and name.rsplit(".", 1)[-1] in {"q_proj", "v_proj"}]
        fit_adapter(run, config, receipt["revision"], actor.model, targets, rows, data_binding)
    finally:
        actor.close()


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = {**protocol["whole_proof_sft"], **protocol["ouro_sft"]}
    fit_ouro(root, root / "ouro-sft-20261203-a", root / "sft-20261203-a", config)


if __name__ == "__main__":
    main()
