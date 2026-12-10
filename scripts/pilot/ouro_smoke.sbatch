#!/bin/bash
#SBATCH --job-name=rl-ouro-smoke
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

set -euo pipefail
cd ~/projects/rl-course/kimina-dev-v1
trap 'result=$?; printf "%s\n" "$result" > "run-${SLURM_JOB_ID}.exit"' EXIT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$PWD/cache/hf" HF_MODULES_CACHE="$PWD/cache/ouro-modules-v1"
export PYTHONPATH="$PWD/cache/ouro-python-v1:$PWD/cache/python-v2:$PWD/ouro-v2:$PWD/lean"
runtime="$HOME/projects/mlsys/.venv/bin/python"
sha256sum ouro-v2/grader_pilot.py

"$runtime" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

root = Path.cwd()
sys.path.insert(0, str(root / "ouro-v2"))
from grader_pilot import Generator, extract_body, problem_prompt, verified_candidate
from verify import Verifier


class OuroGenerator(Generator):
    def __init__(self, source, tokenizer, depth):
        config = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=True)
        config.total_ut_steps = depth
        self.torch = torch
        self.tokenizer = tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(
            source, local_files_only=True, trust_remote_code=True, config=config, torch_dtype=torch.float32
        ).to("cuda").eval()

    def recurrent_cache(self):
        # Ouro indexes the KV cache by recurrent pass and base decoder layer.
        # Reserve all slots before the upstream model decides whether to replace the cache.
        cache = DynamicCache()
        cache.append_new_layers(self.model.config.num_hidden_layers * self.model.config.total_ut_steps - 1)
        return cache

    def _sample_tails(self, inputs, maximum, stop):
        return super()._sample_tails(inputs, maximum, stop, past_key_values=self.recurrent_cache())


torch.set_float32_matmul_precision("highest")
receipt = json.loads((root / "ouro-weight-receipt.json").read_text())
source = Path(snapshot_download(receipt["model"], revision=receipt["revision"], local_files_only=True))
for name in ("config.json", "configuration_ouro.py", "modeling_ouro.py", "tokenizer_config.json", "tokenizer.json"):
    if hashlib.sha256((source / name).read_bytes()).hexdigest() != receipt["sha256"][name]:
        raise ValueError(f"Source changed after Ouro preparation: {name}")

tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
tokenizer.padding_side = "left"
statement = "(n : ℕ) : n + 0 = n"
prompt = problem_prompt(statement)
conversation = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, enable_thinking=True)
batch = tokenizer(text, add_special_tokens=False, return_tensors="pt").to("cuda")
limits = {"thinking_tokens_including_closure": 96, "lean_tokens_including_eos": 96, "force_lean_fence": True}
results = []
with Verifier(root / "cache/lean-runtime", root / "ouro-smoke-lean") as verifier:
    if verifier.check(statement, "  exact Nat.add_zero n")["status"] != "accepted":
        raise ValueError("Known positive Lean control failed")
    for depth in (2, 4):
        actor = OuroGenerator(source, tokenizer, depth)
        called = []
        hook = actor.model.model.layers[0].register_forward_hook(lambda *_: called.append(True))
        cache = actor.recurrent_cache()
        with torch.inference_mode():
            output = actor.model(**batch, use_cache=True, past_key_values=cache)
            finite = torch.isfinite(output.logits).all().item()
        hook.remove()
        if not finite or len(called) != depth:
            raise RuntimeError(f"Recurrent smoke check failed at depth {depth}: {len(called)} passes")
        with torch.inference_mode():
            next_id = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            attention = torch.cat((batch.attention_mask, torch.ones_like(next_id)), dim=-1)
            increment = actor.model(input_ids=next_id, attention_mask=attention,
                                    use_cache=True, past_key_values=cache).logits[:, -1].float()
            direct = actor.model(input_ids=torch.cat((batch.input_ids, next_id), dim=-1),
                                 attention_mask=attention, use_cache=False).logits[:, -1].float()
            torch.testing.assert_close(increment, direct, rtol=0.0002, atol=0.002)
            cache_error = (increment - direct).abs().max().item()
        print("prefill", depth, len(called), cache_error, flush=True)
        del output, cache, increment, direct
        rollouts = actor.generate_whole_proofs([prompt, prompt + "\nUse the hypotheses."], limits, seed=6210)
        verdicts = [verified_candidate(verifier, statement, extract_body(rollout["text"], statement))
                    for rollout in rollouts]
        results.append({"configured_passes": depth, "observed_prefill_passes": len(called), "finite": finite,
                        "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                        "cached_vs_uncached_max_abs_logit_error": cache_error,
                        "generation": rollouts, "verdicts": verdicts})
        print(depth, len(called), cache_error, [verdict["status"] for verdict in verdicts], flush=True)
        actor.close()
        torch.cuda.reset_peak_memory_stats()

report = {"revision": receipt["revision"], "slurm_job": os.environ["SLURM_JOB_ID"], "dtype": "float32",
          "purpose": "native thinking, finite CUDA prefill, recurrent pass count, generation and Lean integration smoke",
          "results": results}
with Path("ouro-smoke-receipt.json").open("x") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
PY
