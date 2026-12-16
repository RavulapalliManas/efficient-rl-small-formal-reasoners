#!/usr/bin/env python3
"""Small, labeled Qwen3-8B teacher scoring and throughput preflight."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"

# Synthetic Lean-state fixtures have deliberately short gold labels. They test
# whether the teacher distinguishes verified progress from a failed action.
FIXTURES = [
    {
        "id": "accepted_complete_proof",
        "statement": "theorem and_comm (P Q : Prop) : P ∧ Q → Q ∧ P := by sorry",
        "proof_so_far": "intro h\nrcases h with ⟨hp, hq⟩",
        "action": "exact ⟨hq, hp⟩",
        "lean_result": "accepted",
        "before": "P Q : Prop\nhp : P\nhq : Q\n⊢ Q ∧ P",
        "after": "no goals",
        "diagnostic": None,
        "gold_progress": "useful_advance",
        "gold_confidence": "high",
    },
    {
        "id": "failed_wrong_conjunct",
        "statement": "theorem and_comm (P Q : Prop) : P ∧ Q → Q ∧ P := by sorry",
        "proof_so_far": "intro h\nrcases h with ⟨hp, hq⟩",
        "action": "exact ⟨hp, hq⟩",
        "lean_result": "rejected",
        "before": "P Q : Prop\nhp : P\nhq : Q\n⊢ Q ∧ P",
        "after": None,
        "diagnostic": "The term has type P ∧ Q but the goal is Q ∧ P.",
        "gold_progress": "no_clear_advance",
        "gold_confidence": "high",
    },
    {
        "id": "accepted_useful_setup",
        "statement": "theorem imp_trans (P Q R : Prop) : (P → Q) → (Q → R) → P → R := by sorry",
        "proof_so_far": "intro hpq hqr hp",
        "action": "have hq : Q := hpq hp",
        "lean_result": "accepted",
        "before": "P Q R : Prop\nhpq : P → Q\nhqr : Q → R\nhp : P\n⊢ R",
        "after": "P Q R : Prop\nhpq : P → Q\nhqr : Q → R\nhp : P\nhq : Q\n⊢ R",
        "diagnostic": None,
        "gold_progress": "useful_advance",
        "gold_confidence": "high",
    },
    {
        "id": "accepted_no_progress",
        "statement": "theorem id_nat (n : Nat) : n = n",
        "proof_so_far": "",
        "action": "skip",
        "lean_result": "accepted",
        "before": "n : Nat\n⊢ n = n",
        "after": "n : Nat\n⊢ n = n",
        "diagnostic": None,
        "gold_progress": "no_clear_advance",
        "gold_confidence": "high",
    },
]

SCHEMA = {
    "diagnosis": "one short sentence",
    "hint": "one next action or mathematical idea",
    "confidence": "high|medium|low|unsure",
    "progress": "useful_advance|no_clear_advance|unsure",
    "evidence": "specific goal or hypothesis change, or null",
}


def make_prompt(tokenizer, fixture):
    payload = {k: fixture.get(k) for k in (
        "statement", "proof_so_far", "action", "lean_result", "before", "after", "diagnostic")}
    user = (
        "Judge this Lean proof step using only the supplied Lean record. Return one JSON object, "
        "no markdown, with exactly these fields: diagnosis (string), hint (string), confidence "
        "(high, medium, low, unsure), progress (useful_advance, no_clear_advance, unsure), "
        "evidence (string or null). Mark progress only for an accepted action supported by a "
        "concrete change in goals or hypotheses. Keep diagnosis and hint brief.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)


def parse_json(text):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    required = set(SCHEMA)
    if not isinstance(value, dict) or set(value) != required or value.get("confidence") not in {"high", "medium", "low", "unsure"}:
        return None
    if value.get("progress") not in {"useful_advance", "no_clear_advance", "unsure"}:
        return None
    if not isinstance(value.get("diagnosis"), str) or not isinstance(value.get("hint"), str):
        return None
    if value.get("evidence") is not None and not isinstance(value.get("evidence"), str):
        return None
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("teacher_preflight.jsonl"))
    args = ap.parse_args()

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable: teacher preflight requires a GPU.")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("Current CUDA device does not support BF16.")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    print(json.dumps({"event": "gpu_check", "device": props.name,
                      "total_gib": round(total_bytes / 2**30, 2),
                      "free_gib": round(free_bytes / 2**30, 2),
                      "bf16_supported": True}), flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.cuda.reset_peak_memory_stats(device)
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16,
        device_map="cuda:0")
    model.eval()
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - load_started
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    elapsed = 0.0
    gen_tokens = 0
    for fixture in FIXTURES:
        prompt = make_prompt(tokenizer, fixture)
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        if prompt_tokens > 4096:
            raise ValueError(f"Fixture {fixture['id']} exceeds the 4,096-token input budget.")
        encoded = encoded.to("cuda:0")
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(**encoded, do_sample=False, max_new_tokens=256,
                                       use_cache=True, pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        completion_ids = generated[0, encoded["input_ids"].shape[-1]:]
        raw = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        judgment = parse_json(raw)
        n_tokens = int(completion_ids.numel())
        elapsed += seconds
        gen_tokens += n_tokens
        row = {
            "fixture_id": fixture["id"], "gold_progress": fixture["gold_progress"],
            "gold_confidence": fixture["gold_confidence"], "judgment": judgment,
            "json_valid": judgment is not None,
            "progress_match": judgment is not None and judgment["progress"] == fixture["gold_progress"],
            "raw_completion": raw, "prompt_tokens": prompt_tokens,
            "generated_tokens": n_tokens, "seconds": round(seconds, 4),
            "tokens_per_second": round(n_tokens / seconds, 2) if seconds else None,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
            "model": MODEL, "revision": REVISION, "dtype": "bfloat16",
        }
        rows.append(row)
        print(json.dumps({"event": "fixture", **row}, ensure_ascii=False), flush=True)

    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "event": "summary", "model": MODEL, "revision": REVISION,
        "fixture_count": len(rows), "valid_json": sum(r["json_valid"] for r in rows),
        "progress_matches": sum(r["progress_match"] for r in rows),
        "load_seconds": round(load_seconds, 3),
        "mean_seconds_per_fixture": round(elapsed / len(rows), 3),
        "aggregate_generated_tokens_per_second": round(gen_tokens / elapsed, 2) if elapsed else None,
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
        "output": str(args.output),
    }
    print(json.dumps(summary), flush=True)
    del model


if __name__ == "__main__":
    main()
