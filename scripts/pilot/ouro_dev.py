"""Run the paired recurrent-depth whole-proof DEV pilot after cache preflight."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from grader_pilot import Generator, extract_body, problem_prompt, stable_problems, verified_candidate, write_row
from verify import Verifier


class OuroGenerator(Generator):
    def __init__(self, source, tokenizer, depth, adapter=None, trainable_adapter=False):
        config = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=True)
        config.total_ut_steps = depth
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            source, local_files_only=True, trust_remote_code=True, config=config, torch_dtype=torch.float32
        ).to("cuda").eval()
        if adapter is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=trainable_adapter).eval()

    def recurrent_cache(self):
        config = self.model.config
        cache = DynamicCache()
        cache.append_new_layers(config.num_hidden_layers * config.total_ut_steps - 1)
        return cache

    def _sample_tails(self, inputs, maximum, stop):
        return super()._sample_tails(inputs, maximum, stop, past_key_values=self.recurrent_cache())


def checkpoint(root):
    receipt = json.loads((root / "ouro-weight-receipt.json").read_text())
    smoke = json.loads((root / "ouro-smoke-receipt.json").read_text())
    if smoke["dtype"] != "float32" or smoke["revision"] != receipt["revision"]:
        raise ValueError("The checkpoint is not covered by the numerical preflight")
    depths = [row["observed_prefill_passes"] for row in smoke["results"] if row["finite"]]
    if depths != [2, 4]:
        raise ValueError("The verified recurrent depths differ from the pilot")
    source = Path(snapshot_download(receipt["model"], revision=receipt["revision"], local_files_only=True))
    for name in ("config.json", "configuration_ouro.py", "modeling_ouro.py", "tokenizer_config.json", "tokenizer.json"):
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != receipt["sha256"][name]:
            raise ValueError(f"Source changed after Ouro preparation: {name}")
    return source, receipt


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    root = Path.cwd()
    run = root / ("ouro-dev-sft-20261203-a" if args.adapter else "ouro-dev-20261203-a")
    config = json.loads((Path(__file__).parent / "protocol.json").read_text())["ouro_dev_pilot"]
    depths = [4] if args.adapter else config["depths"]
    adapter_digest = None
    if args.adapter:
        with (args.adapter / "adapter_model.safetensors").open("rb") as file:
            adapter_digest = hashlib.file_digest(file, "sha256").hexdigest()
    _, dev = stable_problems(root)
    source, receipt = checkpoint(root)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "left"
    limits = {key: config[key] for key in ("thinking_tokens_including_closure", "lean_tokens_including_eos",
                                          "force_lean_fence")}
    run.mkdir()
    with (run / "run-config.json").open("x") as file:
        json.dump({"protocol": config, "checkpoint": receipt, "slurm_job": os.environ["SLURM_JOB_ID"],
                   "depths": depths, "adapter_sha256": adapter_digest}, file, indent=2)
    outcome = {}
    with Verifier(root / "cache/lean-runtime", run / "lean") as verifier:
        for depth in depths:
            actor = OuroGenerator(source, tokenizer, depth, adapter=args.adapter)
            results = Counter()
            try:
                for example in config["examples"]:
                    item, seed = example["id"], example["seed"]
                    statement = dev[item]["statement"]
                    generation, = actor.generate_whole_proofs([problem_prompt(statement)], limits, seed)
                    body = extract_body(generation["text"], statement)
                    verdict = verified_candidate(verifier, statement, body)
                    results[verdict["status"]] += 1
                    write_row(run / "rollouts.jsonl", {"id": item, "group": dev[item]["group"], "depth": depth,
                              "statement": statement, "generation": generation, "body": body, "verdict": verdict,
                              "peak_cuda_bytes": torch.cuda.max_memory_allocated()})
                    print(item, depth, generation["new_tokens"], verdict["status"], flush=True)
            finally:
                actor.close()
                torch.cuda.reset_peak_memory_stats()
            outcome[depth] = results
    with (run / "recount.json").open("x") as stream:
        json.dump({"outcomes": outcome, "theorems": len(config["examples"]), "dtype": "float32"}, stream, indent=2)
    print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
