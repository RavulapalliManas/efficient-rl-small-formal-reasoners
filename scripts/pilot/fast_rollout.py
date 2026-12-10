"""Fast rollouts for the Qwen student: batched vLLM sampling and a pool of warm Lean REPLs.

The sampler reproduces the two-segment episode of student_policy_rl.episode(): a thought that stops at the reasoning
delimiter or an end token, a forced delimiter when the thought reaches its cap, then the Lean fence, the frozen case
prefix and a sampled proof. Each attempt gets its own request seed, so a group of attempts is never one repeated sample.

Memory: vLLM holds gpu_memory_utilization times the GPU slice. Each Lean REPL holds one imported Mathlib environment in
host memory, so the pool size comes from the job's CPU and memory limits. Rows are written one at a time.

Subcommands (inside a Slurm GPU allocation, in the vLLM environment):
  merge   Merge the SFT LoRA adapter into the base weights once, and check that the merged logits equal the adapter logits.
  bench   EXP-034: sample registered control arms with vLLM, check them with the Lean pool, and re-check the saved
          bodies of the old run with the pool.
  parity  EXP-034: compare vLLM sampled log probabilities with a teacher-forced recomputation, in a new process.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
import shutil
import statistics
import time
from pathlib import Path

from collect_progress import complete_body
from grader_pilot import problem_prompt, read_rows, verified_candidate, write_row
from reward_viability import FENCE
from whole_proof_sft import digest_file, save


RUNTIME_STATUSES = {"timeout", "crash", "setup_error"}


def attempt_seed(seed, case_id):
    """The even per-attempt seed of the separate-seed control arms (frozen_student_controls.sampling_seed)."""
    return 2 * int.from_bytes(hashlib.sha256(f"{seed}:{case_id}".encode()).digest()[:7], "big")


def duplicate_share(rows):
    """Share of groups with two or more attempts whose sampled sequences are all equal. A broken seed gives 1.0."""
    groups = {}
    for row in rows:
        groups.setdefault(row["id"], []).append(tuple(row["sequence"]))
    multi = [items for items in groups.values() if len(items) > 1]
    if not multi:
        return 0.0
    return sum(len(set(items)) == 1 for items in multi) / len(multi)


def end_segment(tokens, finish_reason, stop_reason, stops):
    """Return the sampled tokens of one segment with its stop token, as Hugging Face generate() returns them."""
    tokens = list(tokens)
    if finish_reason == "stop" and (not tokens or tokens[-1] not in stops):
        if not isinstance(stop_reason, int) or stop_reason not in stops:
            raise ValueError(f"A segment stopped without a known stop token: {stop_reason!r}")
        return tokens + [stop_reason], True
    return tokens, False


class VllmSampler:
    def __init__(self, model_dir, *, gpu_memory_utilization, max_model_len, max_num_seqs, logprobs_mode, adapter=None):
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        # The base snapshot has no generation_config.json (job 2553). Hugging Face then builds the generation config
        # from the model config, as the old Generator._eos_ids() saw it.
        try:
            eos = GenerationConfig.from_pretrained(model_dir, local_files_only=True).eos_token_id
        except OSError:
            eos = GenerationConfig.from_model_config(AutoConfig.from_pretrained(model_dir, local_files_only=True)).eos_token_id
        eos = eos if eos is not None else self.tokenizer.eos_token_id
        self.eos = eos if isinstance(eos, list) else [eos]
        delimiter = self.tokenizer.encode("</think>", add_special_tokens=False)
        if len(delimiter) != 1:
            raise ValueError("Expected a single tokenizer reasoning delimiter")
        self.delimiter = delimiter[0]
        lora = {}
        self.lora_request = None
        if adapter is not None:
            # Job 2552: vLLM serves the unmerged adapter with log probabilities that match the PEFT trainer path.
            rank = json.loads((Path(adapter) / "adapter_config.json").read_text())["r"]
            lora = {"enable_lora": True, "max_lora_rank": max(8, rank), "max_loras": 1}
            self.lora_request = LoRARequest("policy", 1, str(adapter))
        self.max_model_len = max_model_len
        self.llm = LLM(model=str(model_dir), dtype="bfloat16", seed=0, gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, max_num_seqs=max_num_seqs, logprobs_mode=logprobs_mode, **lora)

    def set_adapter(self, path, lora_id):
        """Serve a new adapter file under a new LoRA id, so vLLM cannot reuse the cached weights of the old one."""
        from vllm.lora.request import LoRARequest

        if self.lora_request is None or lora_id == self.lora_request.lora_int_id:
            raise ValueError("A new adapter needs a sampler with LoRA enabled and a new LoRA id")
        self.lora_request = LoRARequest(f"policy-{lora_id}", lora_id, str(path))

    def _segment(self, prompts, seeds, limit, stops, limits):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        params = [SamplingParams(n=1, seed=seed, temperature=limits["temperature"], top_k=limits["top_k"],
                                 top_p=limits["top_p"], max_tokens=limit, stop_token_ids=list(stops), logprobs=0,
                                 detokenize=False, skip_special_tokens=False,
                                 # Job 2554: vLLM also stops on the tokenizer's end token, which the old generator
                                 # never stopped on. Only the explicit stop tokens end a segment.
                                 ignore_eos=True) for seed in seeds]
        started = time.monotonic()
        outputs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params,
                                    lora_request=self.lora_request, use_tqdm=False)
        seconds = time.monotonic() - started
        results = []
        for output in outputs:
            item = output.outputs[0]
            tokens, appended = end_segment(item.token_ids, item.finish_reason, item.stop_reason, set(stops))
            logprobs = [step[token].logprob for step, token in zip(item.logprobs or [], item.token_ids)]
            results.append({"tokens": tokens, "appended_stop": appended, "logprobs": logprobs})
        return results, seconds

    def prompt_ids(self, case):
        rendered = self.tokenizer.apply_chat_template([{"role": "user", "content": problem_prompt(case["statement"])}],
                                                      tokenize=False, add_generation_prompt=True, enable_thinking=True)
        return self.tokenizer.encode(rendered, add_special_tokens=False)

    def context_need(self, case, limits):
        """The longest sequence one attempt can reach: prompt, thought, forced delimiter, fence and prefix, proof."""
        prefix = self.tokenizer.encode(FENCE + case.get("prefix", ""), add_special_tokens=False)
        return len(self.prompt_ids(case)) + limits["reasoning_tokens"] + 1 + len(prefix) + limits["suffix_tokens"]

    def check_context(self, cases, limits):
        """Stop before sampling if any case could outgrow the engine context, where vLLM would cut or refuse it."""
        long = [(case["id"], need) for case in cases if (need := self.context_need(case, limits)) > self.max_model_len]
        if long:
            raise ValueError(f"{len(long)} cases need more than max_model_len {self.max_model_len}: {long[:5]}")
        return max(self.context_need(case, limits) for case in cases)

    def sample(self, attempts, limits):
        """attempts: dicts with case (id, group, statement, prefix) and stream (the attempt seed)."""
        if limits.get("first_proof_token_exclusions"):
            raise ValueError("First-token exclusions are not implemented in the vLLM sampler")
        tok = self.tokenizer
        prompts = [self.prompt_ids(attempt["case"]) for attempt in attempts]
        thoughts, thought_seconds = self._segment(prompts, [a["stream"] for a in attempts], limits["reasoning_tokens"] - 1,
                                                  [self.delimiter, *self.eos], limits)
        contexts, forced = [], []
        for prompt, thought in zip(prompts, thoughts, strict=True):
            context = prompt + thought["tokens"]
            closing = []
            if thought["tokens"][-1] not in self.eos and thought["tokens"][-1] != self.delimiter:
                closing.append(len(context))
                context = context + [self.delimiter]
            contexts.append(context)
            forced.append(closing)
        proof_index = [i for i, context in enumerate(contexts) if context[-1] == self.delimiter]
        prefixes = {i: tok.encode(FENCE + attempts[i]["case"]["prefix"], add_special_tokens=False) for i in proof_index}
        proofs, proof_seconds = self._segment([contexts[i] + prefixes[i] for i in proof_index],
                                              [attempts[i]["stream"] + 1 for i in proof_index], limits["suffix_tokens"],
                                              self.eos, limits)
        by_index = dict(zip(proof_index, proofs, strict=True))
        rows = []
        for i, attempt in enumerate(attempts):
            case, thought = attempt["case"], thoughts[i]
            prefix = prefixes.get(i, [])
            tail = by_index[i]["tokens"] if i in by_index else []
            if i in by_index:
                prefix_text = FENCE + case["prefix"]
                surface = tok.decode(prefix + (tail[:-1] if tail and tail[-1] in self.eos else tail),
                                     skip_special_tokens=False)
                if not surface.startswith(prefix_text):
                    raise ValueError("A sampled proof changed the frozen Lean prefix")
                body = complete_body("</think>" + surface)
            else:
                surface, body = "", ""
            start = len(prompts[i]) + len(thought["tokens"]) + len(forced[i]) + len(prefix)
            # A stop token that end_segment restored was not sampled and has no log probability, so like the forced
            # delimiter it is context, not a sampled position. This keeps positions and log probabilities aligned.
            thought_sampled = len(thought["tokens"]) - bool(thought["appended_stop"])
            tail_sampled = len(tail) - bool(i in by_index and by_index[i]["appended_stop"])
            positions = list(range(len(prompts[i]), len(prompts[i]) + thought_sampled))
            positions += list(range(start, start + tail_sampled))
            logprobs = thought["logprobs"] + (by_index[i]["logprobs"] if i in by_index else [])
            if len(positions) != len(logprobs):
                raise ValueError(f"Sampled positions ({len(positions)}) and log probabilities ({len(logprobs)}) differ")
            rows.append({"id": case["id"], "group": case["group"], "statement": case["statement"],
                         "stream": attempt["stream"], "context_ids": contexts[i], "sequence": contexts[i] + prefix + tail,
                         "sampled_positions": positions, "forced_closure_positions": forced[i],
                         "thought_sampled": len(thought["tokens"]),
                         "proof_cap_hit": bool(tail and len(tail) == limits["suffix_tokens"] and tail[-1] not in self.eos),
                         "body": body, "appended_stop": [thought["appended_stop"], by_index.get(i, {}).get("appended_stop")],
                         "sampler_logprobs": logprobs,
                         "generation": {"text": "</think>" + surface, "prefix_token_ids": prefix, "suffix_token_ids": tail}})
        return rows, {"thought_seconds": thought_seconds, "proof_seconds": proof_seconds,
                      "sampled_tokens": sum(len(row["sampled_positions"]) for row in rows)}


class LeanPool:
    """Independent warm Lean REPLs. Each check takes one free REPL, so one REPL never serves two threads at once."""

    def __init__(self, runtime, output, workers, timeout=20):
        import verify

        self.free = queue.Queue()
        self.verifiers = [verify.Verifier(runtime, Path(output) / f"worker-{i}", timeout=timeout) for i in range(workers)]
        for verifier in self.verifiers:
            self.free.put(verifier)
        self.executor = concurrent.futures.ThreadPoolExecutor(workers)

    def _check(self, item):
        verifier = self.free.get()
        try:
            return verified_candidate(verifier, *item)
        finally:
            self.free.put(verifier)

    def check_many(self, items):
        """Return the verdicts in the order of items.

        Job 2556: with 5 REPLs and vLLM on 6 CPUs, 3 saved bodies that one REPL had rejected timed out. A timeout under
        load says nothing about the proof, so each timeout is checked again alone after the batch. The verdict keeps the
        first timeout in loaded_timeout. A crash or a setup error (for example a Mathlib re-import that timed out, or a
        REPL killed between checks) says nothing about the proof either, so it is checked again the same way and kept
        in loaded_runtime_failure (EXP-034 code review).
        """
        verdicts = list(self.executor.map(self._check, items))
        for index, verdict in enumerate(verdicts):
            if verdict["status"] in RUNTIME_STATUSES:
                key = "loaded_timeout" if verdict["status"] == "timeout" else "loaded_runtime_failure"
                verdicts[index] = {**self._check(items[index]), key: verdict}
        return verdicts

    def stats(self):
        return {"lean_calls": sum(v.lean_calls for v in self.verifiers),
                "lean_processes": sum(v.lean_processes for v in self.verifiers),
                "setup_seconds": sum(v.setup_seconds for v in self.verifiers)}

    def close(self):
        self.executor.shutdown(wait=True)
        for verifier in self.verifiers:
            verifier.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def merge(adapter, base, out):
    """Write base + LoRA as one bf16 model.

    Job 2550 stopped this step at a fixed bar: the merged bf16 logits differed from the bf16 adapter logits by 0.53,
    above 0.25. That bar had no measured noise floor. The check now takes a float32 adapter model as the reference,
    measures the error of the bf16 adapter model against it (the floor), and stops if the merged model's error is more
    than twice the floor or its top-1 token agrees with the reference at fewer than 99% of positions.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    if out.exists():
        receipt = json.loads((out / "merge-receipt.json").read_text())
        if receipt["adapter_sha256"] != digest_file(adapter / "adapter_model.safetensors"):
            raise ValueError("The merged model was made from a different adapter")
        return receipt
    staging = out.with_name(out.name + f"-{os.environ['SLURM_JOB_ID']}")
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    probe = tokenizer.encode(problem_prompt("(n : ℕ) (h : 0 < n) : Nat.gcd n n = n"), return_tensors="pt").to("cuda")

    def adapter_model(dtype):
        model = Qwen3_5ForConditionalGeneration.from_pretrained(base, dtype=dtype, local_files_only=True).to("cuda")
        return PeftModel.from_pretrained(model, adapter).eval()

    with torch.inference_mode():
        reference_model = adapter_model(torch.float32)
        reference = reference_model(input_ids=probe).logits.float()
        del reference_model
        torch.cuda.empty_cache()
        peft = adapter_model(torch.bfloat16)
        lora_modules = sum(1 for name, _ in peft.named_modules() if name.endswith("lora_A"))
        if not lora_modules:
            raise ValueError("No LoRA module was loaded from the adapter")
        unmerged = peft(input_ids=probe).logits.float()
        merged = peft.merge_and_unload()
        actual = merged(input_ids=probe).logits.float()

    def compare(logits):
        log_p, log_q = reference.log_softmax(-1), logits.log_softmax(-1)
        return {"max_abs_logit": (logits - reference).abs().max().item(),
                "max_abs_logprob_top50": (log_q - log_p).gather(-1, reference.topk(50, -1).indices).abs().max().item(),
                "mean_kl": (log_p.exp() * (log_p - log_q)).sum(-1).mean().item(),
                "top1_agreement": (logits.argmax(-1) == reference.argmax(-1)).float().mean().item()}

    floor, error = compare(unmerged), compare(actual)
    if error["max_abs_logit"] > 2 * floor["max_abs_logit"] or error["top1_agreement"] < 0.99:
        raise ValueError(f"Merged model fails the noise-floor check: merged {error}, bf16 adapter {floor}")
    merged.save_pretrained(staging)
    tokenizer.save_pretrained(staging)
    for item in Path(base).iterdir():
        if item.is_file() and item.suffix in (".json", ".txt", ".jinja") and not (staging / item.name).exists():
            shutil.copy(item, staging / item.name)
    receipt = {"adapter_sha256": digest_file(adapter / "adapter_model.safetensors"), "base": str(base),
               "lora_modules": lora_modules, "probe_positions": probe.shape[-1],
               "bf16_adapter_vs_float32": floor, "merged_vs_float32": error, "slurm_job": os.environ["SLURM_JOB_ID"]}
    save(staging / "merge-receipt.json", receipt)
    staging.rename(out)
    print(json.dumps({"merge": receipt}), flush=True)
    return receipt


def truncated_logprobs(logits, targets, limits):
    """Log probabilities of targets after temperature, top-k and then top-p, as the Hugging Face and vLLM samplers do.
    A target outside the kept set is marked outside; its value is 0 so that it never reaches a loss as -inf."""
    import torch

    top = torch.topk(logits.float() / limits["temperature"], limits["top_k"], dim=-1)
    probs = top.values.softmax(-1)
    keep = probs.cumsum(-1) - probs < limits["top_p"]
    chosen = (top.indices == targets.unsqueeze(1)) & keep
    values = top.values.masked_fill(~keep, -torch.inf).log_softmax(-1)
    return values.masked_fill(~chosen, 0.0).sum(-1), chosen.any(-1)


def sampled_logprobs(model, row, limits, chunk=512, grad=False):
    """Log probabilities of the sampled tokens, with the vocabulary projection done in chunks of positions.

    Job 2556 ran out of memory when it projected about 4,000 positions onto the 248k-token vocabulary at once
    (7.28 GiB). The final hidden states are computed once; each chunk is projected, reduced and dropped. With grad,
    each chunk is checkpointed, so its logits are recomputed in the backward pass instead of kept.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = inner.lm_head.weight.device
    positions = torch.tensor(row["sampled_positions"], device=device)
    ids = torch.tensor([row["sequence"]], device=device)
    with torch.set_grad_enabled(grad):
        hidden = inner.model(input_ids=ids, use_cache=False).last_hidden_state[0, positions - 1]
        targets = ids[0, positions]

        def part(h, t):
            return truncated_logprobs(inner.lm_head(h), t, limits)

        pieces = [checkpoint(part, hidden[i:i + chunk], targets[i:i + chunk], use_reentrant=False) if grad
                  else part(hidden[i:i + chunk], targets[i:i + chunk]) for i in range(0, len(targets), chunk)]
    return torch.cat([p[0] for p in pieces]), torch.cat([p[1] for p in pieces])


def check_chunked(model, row, limits, positions=64):
    """Stop if the chunked hidden-state path differs from the model's own logits on the first sampled positions."""
    import torch

    short = {"sequence": row["sequence"], "sampled_positions": row["sampled_positions"][:positions]}
    with torch.no_grad():
        chunked, inside = sampled_logprobs(model, short, limits, chunk=16)
        index = torch.tensor(short["sampled_positions"], device=chunked.device)
        ids = torch.tensor([row["sequence"]], device=chunked.device)
        direct = model(input_ids=ids, logits_to_keep=index - 1, use_cache=False).logits[0]
        expected, expected_inside = truncated_logprobs(direct, ids[0, index], limits)
    difference = (chunked - expected).abs().max().item()
    if not torch.equal(inside, expected_inside) or difference > 0.05:
        raise ValueError(f"Chunked log probabilities differ from the model logits by {difference}")
    return difference


def recompute_logprobs(model, row, limits):
    """Teacher-forced log probabilities of the sampled tokens; -inf marks a token outside the recomputed support."""
    logprobs, inside = sampled_logprobs(model, row, limits)
    return [value if keep else float("-inf") for value, keep in zip(logprobs.tolist(), inside.tolist())]


def bench(root, args, protocol=None):
    protocol = protocol or json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["fast_rollout_benchmark"]
    run = root / config["run"]
    screen = protocol["fresh_train_screen"]
    limits = {key: protocol["student_policy_rl"][key] for key in ("temperature", "top_k", "top_p")}
    limits.update(reasoning_tokens=screen["thinking_tokens"], suffix_tokens=screen["proof_tokens"])
    adapter = root / config["adapter"]
    adapter_sha256 = digest_file(adapter / "adapter_model.safetensors")
    archived = json.loads((root / screen["policy_receipts"] / "qwen" / "run-config.json").read_text())["actor"]
    if adapter_sha256 != archived["adapter_sha256"]:
        raise ValueError("The adapter differs from the adapter that the screen scored")
    base = Path(os.environ["QWEN_SNAPSHOT"])
    sampler = VllmSampler(base, gpu_memory_utilization=config["gpu_memory_utilization"],
                          max_model_len=config["max_model_len"], max_num_seqs=config["max_num_seqs"],
                          logprobs_mode="processed_logprobs", adapter=adapter)
    # Preflight before the run folder exists: a failed start must not use up the run name (jobs 2553 and 2554).
    first = read_rows(root / config["control_run"] / "qwen" / config["arms"][0] / "attempts.jsonl")[:4]
    sampler.sample([{"case": {"id": r["id"], "group": r["group"], "statement": r["statement"], "prefix": ""},
                     "stream": r["sampling_seed"]} for r in first], limits)
    run.mkdir()
    save(run / "run-config.json", {"protocol": config, "limits": limits, "adapter_sha256": adapter_sha256, "base": str(base),
                                   "slurm_job": os.environ["SLURM_JOB_ID"], "workers": args.workers})
    import verify
    verify.HEADER += "set_option autoImplicit false\n"
    summary = {}
    with LeanPool(root / "cache/lean-runtime", run / "lean", args.workers) as pool:
        for arm in config["arms"]:
            source = root / config["control_run"] / "qwen" / arm / "attempts.jsonl"
            old = read_rows(source)
            if digest_file(source) != config["control_sha256"][arm]:
                raise ValueError(f"The saved rows of {arm} changed")
            attempts = [{"case": {"id": r["id"], "group": r["group"], "statement": r["statement"], "prefix": ""},
                         "stream": r["sampling_seed"], "seed": r["seed"]} for r in old]
            if any(a["stream"] != attempt_seed(a["seed"], a["case"]["id"]) for a in attempts):
                raise ValueError(f"The saved sampling seeds of {arm} differ from the separate-seed rule")
            old_ends = {r["generation"]["suffix_token_ids"][-1] for r in old
                        if r["generation"]["suffix_token_ids"] and not r["proof_cap_hit"]}
            if not old_ends <= set(sampler.eos):
                raise ValueError(f"The old proofs stop on tokens {old_ends} outside the sampler end tokens {sampler.eos}")
            started = time.monotonic()
            rows, timing = sampler.sample(attempts, limits)
            sample_wall = time.monotonic() - started
            started = time.monotonic()
            verdicts = pool.check_many([(row["statement"], row["body"]) for row in rows])
            lean_wall = time.monotonic() - started
            (run / arm).mkdir()  # Job 2555: write_row does not make folders.
            for row, verdict, attempt in zip(rows, verdicts, attempts, strict=True):
                row.update(verdict=verdict, seed=attempt["seed"])
                write_row(run / arm / "attempts.jsonl", row)
            started = time.monotonic()
            recheck = pool.check_many([(r["statement"], r["body"]) for r in old])
            recheck_wall = time.monotonic() - started
            # A timeout or a crash can change between runs, so only the other verdicts must repeat exactly.
            mismatches = [{"id": r["id"], "seed": r["seed"], "old": r["verdict"]["status"], "new": v["status"]}
                          for r, v in zip(old, recheck, strict=True)
                          if r["verdict"]["status"] not in RUNTIME_STATUSES
                          and (r["verdict"]["status"], r["verdict"].get("first_error_body_line"))
                          != (v["status"], v.get("first_error_body_line"))]
            runtime_rows = sum(r["verdict"]["status"] in RUNTIME_STATUSES for r in old)
            old_tokens = sum(len(r["sampled_positions"]) for r in old)
            old_seconds = sum(r["generation_seconds"] for r in old)
            summary[arm] = {
                "attempts": len(rows), "groups": len({r["id"] for r in rows}),
                "accepted": sum(r["verdict"]["status"] == "accepted" for r in rows),
                "old_accepted": sum(r["verdict"]["status"] == "accepted" for r in old),
                "groups_with_accepted": len({r["id"] for r in rows if r["verdict"]["status"] == "accepted"}),
                "proof_cap_hits": sum(r["proof_cap_hit"] for r in rows),
                "old_proof_cap_hits": sum(r["proof_cap_hit"] for r in old),
                "sampled_tokens": timing["sampled_tokens"], "sample_wall_seconds": sample_wall, **timing,
                "tokens_per_second": timing["sampled_tokens"] / sample_wall,
                "old_sampled_tokens": old_tokens, "old_generation_seconds": old_seconds,
                "old_tokens_per_second": old_tokens / old_seconds,
                "lean_wall_seconds": lean_wall, "recheck_wall_seconds": recheck_wall,
                "old_lean_seconds": sum(r["verdict"].get("wall_seconds", 0.0) for r in old),
                "recheck_mismatches": mismatches, "recheck_runtime_rows": runtime_rows,
                "recheck_runtime_statuses": sum(v["status"] in RUNTIME_STATUSES for v in recheck), "duplicate_group_share": duplicate_share(rows),
                "appended_stops": sum(bool(x) for r in rows for x in r["appended_stop"]),
                "status_counts": {s: sum(r["verdict"]["status"] == s for r in rows)
                                  for s in sorted({r["verdict"]["status"] for r in rows})}}
            print(json.dumps({arm: summary[arm]}), flush=True)
        summary["lean_pool"] = pool.stats()
    save(run / "summary.json", summary)


def parity(root, protocol=None):
    """Compare vLLM sampled log probabilities with a teacher-forced recomputation. Runs in its own process after bench,
    so the vLLM engine has released the GPU."""
    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    protocol = protocol or json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["fast_rollout_benchmark"]
    run = root / config["run"]
    limits = json.loads((run / "run-config.json").read_text())["limits"]
    from peft import PeftModel

    # The trainer computes log probabilities with the unmerged adapter, so the comparison uses that path.
    base = Qwen3_5ForConditionalGeneration.from_pretrained(Path(os.environ["QWEN_SNAPSHOT"]), dtype=torch.bfloat16,
                                                           local_files_only=True).to("cuda")
    model = PeftModel.from_pretrained(base, root / config["adapter"]).eval()
    probes = read_rows(run / config["arms"][0] / "attempts.jsonl")[:config["logprob_rows"]]
    chunk_check = check_chunked(model, probes[0], limits)
    differences, outside, skipped = [], 0, 0
    for row in probes:
        recomputed = recompute_logprobs(model, row, limits)
        if len(recomputed) != len(row["sampler_logprobs"]):
            skipped += 1  # A restored stop token has no sampled log probability.
            continue
        for new, old in zip(recomputed, row["sampler_logprobs"], strict=True):
            if new == float("-inf"):
                outside += 1
            else:
                differences.append(abs(new - old))
    result = {"rows": len(probes), "skipped_rows": skipped, "chunk_check_max_abs": chunk_check, "tokens": len(differences) + outside,
              "outside_recomputed_support": outside,
              "mean_abs": statistics.fmean(differences) if differences else None,
              "max_abs": max(differences) if differences else None}
    save(run / "logprob-parity.json", result)
    print(json.dumps({"logprob_parity": result}), flush=True)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("merge", "bench", "parity"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "merge":
        config = json.loads((Path(__file__).parent / "protocol.json").read_text())["fast_rollout_benchmark"]
        base = Path(os.environ["QWEN_SNAPSHOT"])
        print(json.dumps(merge(root / config["adapter"], base, root / config["merged_model"])), flush=True)
        return
    if args.command == "parity":
        parity(root)
        return
    bench(root, args)


if __name__ == "__main__":
    main()
