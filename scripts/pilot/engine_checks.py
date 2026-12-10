"""EXP-034 follow-up checks of two engine features that the RL loop needs. No model is updated.

  lora     Serve the SFT LoRA adapter in vLLM without merging, and compare its sampled log probabilities with a
           teacher-forced Hugging Face + PEFT recomputation. A policy update then only needs a new adapter file.
  swap     Check that VllmSampler.set_adapter serves a new adapter file. vLLM samples with the SFT adapter, then with a
           copy whose lora_B is scaled by 3, then with the SFT adapter again. A teacher-forced PEFT pass scores each
           sample set under both adapters. A stale adapter shows as a match with the wrong adapter.
  tactic   Check that the pinned Lean REPL runs single tactics from a saved proof state, with known answers, and record
           the resident memory of one REPL after the Mathlib import.

Memory: lora holds vLLM at gpu_memory_utilization 0.5 of the slice, then one bf16 model in a new process. tactic holds one
Lean REPL.
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path


def lora(root, out, rows):
    import subprocess
    import sys

    config = json.loads((Path(__file__).parent / "protocol.json").read_text())["fast_rollout_benchmark"]
    adapter = root / config["adapter"]
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    print(json.dumps({"adapter_config": {k: adapter_config.get(k) for k in ("r", "lora_alpha", "target_modules")}}),
          flush=True)
    samples = out / "lora-samples.jsonl"
    if not samples.exists():
        # vLLM runs in a child process so that the GPU is free for the recomputation in this process.
        subprocess.run([sys.executable, __file__, "lora-sample", "--out", str(out), "--rows", str(rows)], check=True)
    import torch
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration

    from fast_rollout import recompute_logprobs

    base = Path(os.environ["QWEN_SNAPSHOT"])
    model = Qwen3_5ForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True).to("cuda")
    model = PeftModel.from_pretrained(model, adapter).eval()
    limits = {"temperature": 0.65, "top_k": 50, "top_p": 0.9}
    differences, outside = [], 0
    for line in samples.read_text().splitlines():
        row = json.loads(line)
        for new, old in zip(recompute_logprobs(model, row, limits), row["sampler_logprobs"], strict=True):
            if new == float("-inf"):
                outside += 1
            else:
                differences.append(abs(new - old))
    result = {"tokens": len(differences) + outside, "outside_recomputed_support": outside,
              "mean_abs": statistics.fmean(differences), "max_abs": max(differences)}
    (out / "lora-parity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"lora_parity": result}), flush=True)


def lora_sample(root, out, rows):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer

    from grader_pilot import problem_prompt, read_rows

    config = json.loads((Path(__file__).parent / "protocol.json").read_text())["fast_rollout_benchmark"]
    adapter = root / config["adapter"]
    rank = json.loads((adapter / "adapter_config.json").read_text())["r"]
    base = os.environ["QWEN_SNAPSHOT"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    llm = LLM(model=base, dtype="bfloat16", seed=0, gpu_memory_utilization=0.5, max_model_len=4096, max_num_seqs=64,
              enable_lora=True, max_lora_rank=max(8, rank), logprobs_mode="processed_logprobs")
    source = read_rows(root / config["control_run"] / "qwen" / "fresh_sampled_separate" / "attempts.jsonl")[:rows]
    prompts = [tokenizer.encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": problem_prompt(r["statement"])}], tokenize=False, add_generation_prompt=True,
        enable_thinking=True), add_special_tokens=False) for r in source]
    params = [SamplingParams(seed=2 * i + 1, temperature=0.65, top_k=50, top_p=0.9, max_tokens=512, logprobs=0,
                             detokenize=False) for i in range(len(prompts))]
    request = LoRARequest("sft", 1, str(adapter))
    started = time.monotonic()
    outputs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params, lora_request=request,
                           use_tqdm=False)
    seconds = time.monotonic() - started
    tokens = 0
    with (out / "lora-samples.jsonl").open("x") as handle:
        for prompt, output in zip(prompts, outputs, strict=True):
            item = output.outputs[0]
            sampled = list(item.token_ids)
            tokens += len(sampled)
            handle.write(json.dumps({"sequence": prompt + sampled,
                                     "sampled_positions": list(range(len(prompt), len(prompt) + len(sampled))),
                                     "sampler_logprobs": [s[t].logprob for s, t in zip(item.logprobs, sampled)]}) + "\n")
    print(json.dumps({"lora_sampling": {"rows": len(prompts), "tokens": tokens, "seconds": seconds,
                                        "tokens_per_second": tokens / seconds}}), flush=True)


SWAP_PHASES = (("sft", 1), ("scaled", 2), ("sft_again", 3))


def swap_sample(root, out, rows):
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    from fast_rollout import VllmSampler
    from grader_pilot import problem_prompt, read_rows

    config = json.loads((Path(__file__).parent / "protocol.json").read_text())["fast_rollout_benchmark"]
    adapter = root / config["adapter"]
    scaled = out / "swap-scaled-adapter"
    scaled.mkdir()
    weights = load_file(adapter / "adapter_model.safetensors")
    changed = [k for k in weights if "lora_B" in k]
    if not changed:
        raise ValueError("The adapter has no lora_B weights to scale")
    save_file({k: (3 * v if k in changed else v) for k, v in weights.items()}, scaled / "adapter_model.safetensors")
    (scaled / "adapter_config.json").write_text((adapter / "adapter_config.json").read_text())
    base = os.environ["QWEN_SNAPSHOT"]
    sampler = VllmSampler(base, gpu_memory_utilization=0.5, max_model_len=4096, max_num_seqs=64,
                          logprobs_mode="processed_logprobs", adapter=adapter)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    source = read_rows(root / config["control_run"] / "qwen" / "fresh_sampled_separate" / "attempts.jsonl")[:rows]
    prompts = [tokenizer.encode(tokenizer.apply_chat_template(
        [{"role": "user", "content": problem_prompt(r["statement"])}], tokenize=False, add_generation_prompt=True,
        enable_thinking=True), add_special_tokens=False) for r in source]
    limits = {"temperature": 0.65, "top_k": 50, "top_p": 0.9}
    with (out / "swap-samples.jsonl").open("x") as handle:
        for phase, lora_id in SWAP_PHASES:
            if lora_id > 1:
                sampler.set_adapter(scaled if phase == "scaled" else adapter, lora_id)
            results, _ = sampler._segment(prompts, [2 * i + 1 for i in range(len(prompts))], 256, set(sampler.eos), limits)
            for prompt, result in zip(prompts, results, strict=True):
                sampled = result["tokens"][:len(result["logprobs"])]  # A restored stop token has no log probability.
                handle.write(json.dumps({"phase": phase, "sequence": prompt + sampled,
                                         "sampled_positions": list(range(len(prompt), len(prompt) + len(sampled))),
                                         "sampler_logprobs": result["logprobs"]}) + "\n")
    print(json.dumps({"swap_sampling": {"rows": len(prompts), "lora_B_tensors_scaled": len(changed)}}), flush=True)


def swap(root, out, rows):
    import subprocess
    import sys

    import torch
    from peft import PeftModel
    from transformers import Qwen3_5ForConditionalGeneration

    from fast_rollout import recompute_logprobs

    samples = out / "swap-samples.jsonl"
    if not samples.exists():
        # vLLM runs in a child process so that the GPU is free for the recomputation in this process.
        subprocess.run([sys.executable, __file__, "swap-sample", "--out", str(out), "--rows", str(rows)], check=True)
    config = json.loads((Path(__file__).parent / "protocol.json").read_text())["fast_rollout_benchmark"]
    adapters = {"sft": root / config["adapter"], "scaled": out / "swap-scaled-adapter"}
    data = [json.loads(line) for line in samples.read_text().splitlines()]
    limits = {"temperature": 0.65, "top_k": 50, "top_p": 0.9}
    base = Path(os.environ["QWEN_SNAPSHOT"])
    table = {}
    for name, path in adapters.items():
        model = Qwen3_5ForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True).to("cuda")
        model = PeftModel.from_pretrained(model, path).eval()
        for phase, _ in SWAP_PHASES:
            differences, outside = [], 0
            for row in (r for r in data if r["phase"] == phase):
                for new, old in zip(recompute_logprobs(model, row, limits), row["sampler_logprobs"], strict=True):
                    if new == float("-inf"):
                        outside += 1
                    else:
                        differences.append(abs(new - old))
            table[f"{phase}|{name}"] = {"tokens": len(differences) + outside, "outside": outside,
                                        "mean_abs": statistics.fmean(differences)}
        del model
        torch.cuda.empty_cache()
    matched = [("sft", "sft"), ("scaled", "scaled"), ("sft_again", "sft")]
    passed = all(table[f"{p}|{a}"]["mean_abs"] < 0.05 and table[f"{p}|{a}"]["outside"] <= 0.01 * table[f"{p}|{a}"]["tokens"]
                 for p, a in matched)
    separated = all(table[f"{p}|{other}"]["mean_abs"] >= 4 * table[f"{p}|{a}"]["mean_abs"]
                    for p, a, other in (("sft", "sft", "scaled"), ("scaled", "scaled", "sft"), ("sft_again", "sft", "scaled")))
    by_phase = {phase: [r["sequence"] for r in data if r["phase"] == phase] for phase, _ in SWAP_PHASES}
    same = sum(x == y for x, y in zip(by_phase["sft"], by_phase["sft_again"], strict=True))
    result = {"table": table, "matched_pass": passed, "separated": separated, "pass": passed and separated,
              # Reported, not gated: equal seeds and an equal adapter should give equal tokens when the swap back works.
              "sft_rows_repeated_after_swap_back": [same, len(by_phase["sft"])]}
    (out / "swap-check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"adapter_swap": result}), flush=True)


def environment_check(root, out):
    """Stop a job early, with one list of causes, if the vLLM environment differs from the one the checks passed on."""
    import shutil
    import subprocess
    import sys

    failures, facts = [], {}

    def need(condition, message):
        if not condition:
            failures.append(message)

    env_dir = root / "cache/vllm-env-v1"
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--disable-pip-version-check"], capture_output=True,
                            text=True, check=True).stdout
    (out / "pip-freeze.txt").write_text(freeze)
    lock = Path(__file__).parent / "vllm-env-v1.lock.txt"
    if lock.exists():
        locked, current = set(lock.read_text().split()), set(freeze.split())
        need(locked == current, f"pip freeze differs from the lock: missing {sorted(locked - current)[:5]}, "
                                f"extra {sorted(current - locked)[:5]}")
    facts["lock"] = "matched" if lock.exists() and not failures else "absent" if not lock.exists() else "differs"
    import torch
    import transformers
    import vllm
    import peft
    facts["versions"] = {"vllm": vllm.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__, "python": sys.version.split()[0]}
    need(torch.cuda.is_available(), "CUDA is not available")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        facts["gpu"] = {"name": torch.cuda.get_device_name(), "total_gib": total / 2**30, "free_gib": free / 2**30}
        need(free / total > 0.95, f"Another process holds {(total - free) / 2**30:.2f} GiB of this GPU")
    need(os.environ.get("USE_HUB_KERNELS") == "0", "USE_HUB_KERNELS is not 0 (job 2558)")
    need(os.environ.get("HF_HUB_OFFLINE") == "1", "HF_HUB_OFFLINE is not 1")
    need(shutil.which("ninja") is not None, "ninja is not on PATH (job 2546)")
    need(shutil.which("nvcc") is not None, "nvcc is not on PATH (job 2546)")
    need((root / "cache/cuda-link-v1/libcudart.so").exists(), "cache/cuda-link-v1/libcudart.so is missing (job 2548)")
    jit = Path(os.environ.get("FLASHINFER_JIT_DIR", ""))
    facts["flashinfer_jit_files"] = sum(1 for _ in jit.rglob("*.so")) if jit.is_dir() else 0
    need(facts["flashinfer_jit_files"] > 0, "The FlashInfer JIT cache holds no built kernel")
    snapshot = Path(os.environ.get("QWEN_SNAPSHOT", ""))
    need((snapshot / "config.json").exists() and any(snapshot.glob("*.safetensors")), "The Qwen snapshot is incomplete")
    runtime = root / "cache/lean-runtime"
    for item in ("lean-4.10.0-rc1-linux/bin/lean", "repl/.lake/build/bin/repl", "mathlib"):
        need((runtime / item).exists(), f"Lean runtime lacks {item}")
    cpus = len(os.sched_getaffinity(0))
    facts["cpus"], facts["slurm_cpus"] = cpus, os.environ.get("SLURM_CPUS_PER_TASK")
    facts["memory_limit_gib"] = None
    for limit in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        if limit.exists() and limit.read_text().strip().isdigit():
            facts["memory_limit_gib"] = int(limit.read_text()) / 2**30
    facts["disk_free_gib"] = shutil.disk_usage(root).free / 2**30
    need(facts["disk_free_gib"] > 20, f"Only {facts['disk_free_gib']:.1f} GiB free on the workspace disk")
    result = {"pass": not failures, "failures": failures, **facts}
    (out / "env-check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"env_check": result}), flush=True)
    if failures:
        raise SystemExit(1)


def tactic(root, out):
    import verify

    verify.HEADER += "set_option autoImplicit false\n"
    checker = verify.Verifier(root / "cache/lean-runtime", out / "lean")
    checker._open_warm()
    rss = next((line.split()[1] for line in Path(f"/proc/{checker.proc.pid}/status").read_text().splitlines()
                if line.startswith("VmRSS")), None)

    def send(request):
        """One raw REPL request. Verifier._send only builds command requests, and tactic mode needs other fields."""
        import select

        checker.proc.stdin.write((json.dumps(request, ensure_ascii=False) + "\n\n").encode())
        checker.proc.stdin.flush()
        deadline = time.monotonic() + 60
        while b"\n\n" not in checker.buffer.lstrip(b"\n"):
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([checker.proc.stdout], [], [], remaining)[0]:
                raise TimeoutError("Lean REPL timed out")
            data = os.read(checker.proc.stdout.fileno(), 65536)
            if not data:
                raise EOFError("Lean REPL closed its output")
            checker.buffer += data
        message, _, checker.buffer = checker.buffer.lstrip(b"\n").partition(b"\n\n")
        return json.loads(message)

    results = {"repl_rss_kib_after_import": rss, "cases": []}
    cases = [
        ("(n : ℕ) : n + 0 = n", ["simp"], True),
        ("(a b : ℕ) (h : a = b) : b = a", ["subst h", "rfl"], True),
        ("(a b : ℕ) (h : a = b) : b = a", ["exact h"], False),
        ("(n : ℕ) (h : 0 < n) : Nat.gcd n n = n", ["exact Nat.gcd_self n"], True),
    ]
    for statement, tactics, expected in cases:
        started = time.monotonic()
        response = send({"cmd": f"theorem probe {statement} := by sorry", "env": checker.base})
        states = [s["proofState"] for s in response.get("sorries", [])]
        trace = [{"start": response}]
        solved, failed = False, False
        if len(states) == 1:
            state = states[0]
            for step in tactics:
                reply = send({"tactic": step, "proofState": state})
                trace.append({"tactic": step, "reply": reply})
                if any(m.get("severity") == "error" for m in reply.get("messages", [])) or "proofState" not in reply:
                    failed = True
                    break
                state = reply["proofState"]
                solved = reply.get("goals") == []
        results["cases"].append({"statement": statement, "tactics": tactics, "expected_solved": expected,
                                 "solved": solved and not failed, "seconds": time.monotonic() - started,
                                 "match": (solved and not failed) == expected, "trace": trace})
    checker.close()
    results["all_match"] = all(case["match"] for case in results["cases"])
    (out / "tactic-mode.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps({"tactic_mode": {"all_match": results["all_match"], "rss_kib": rss,
                                      "cases": [(c["statement"], c["solved"], c["expected_solved"]) for c in results["cases"]]}},
                     ensure_ascii=False), flush=True)


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a Slurm allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("env", "lora", "lora-sample", "swap", "swap-sample", "tactic"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", type=int, default=16)
    args = parser.parse_args()
    root, out = Path.cwd(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.command == "env":
        environment_check(root, out)
    elif args.command == "lora":
        lora(root, out, args.rows)
    elif args.command == "lora-sample":
        lora_sample(root, out, args.rows)
    elif args.command == "swap":
        swap(root, out, args.rows)
    elif args.command == "swap-sample":
        swap_sample(root, out, args.rows)
    else:
        tactic(root, out)


if __name__ == "__main__":
    main()
