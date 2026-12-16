#!/usr/bin/env python3
"""Check the Qwen3.5 CUDA fast paths on actual Lean next-move examples."""
import argparse
import gc
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import torch
import transformers.models.qwen3_5.modeling_qwen3_5 as qwen
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_qwen35 import ProofRows, answer_loss, collate_one, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    args = parser.parse_args()
    if not (torch.cuda.is_available() and qwen.is_fast_path_available):
        raise SystemExit("Qwen3.5 did not detect all four CUDA kernel functions")
    print(json.dumps({"device": torch.cuda.get_device_name(),
                      "capability": torch.cuda.get_device_capability(),
                      "kernels": [f"{fn.__module__}.{fn.__name__}" for fn in
                                  (qwen.causal_conv1d_fn, qwen.causal_conv1d_update,
                                   qwen.chunk_gated_delta_rule, qwen.fused_recurrent_gated_delta_rule)]}))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    with TemporaryDirectory() as tmp:
        sample = Path(tmp) / "sample.jsonl"
        with args.rows.open() as source, sample.open("w") as output:
            kept = 0
            for i, line in enumerate(source):
                # Deterministic, spread-out rows near the original mean prompt length.
                if i % 193 == 0 and 450 <= json.loads(line)["input_tokens"] <= 800:
                    output.write(line)
                    kept += 1
                    if kept == 16:
                        break
        rows = ProofRows(sample, tokenizer, end)
        if len(rows) < 8:
            raise RuntimeError("Too few representative rows fit the Qwen tokenizer")

    model = load_model(args.model).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.text_config.use_cache = False
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
    for step in range(3):
        torch.cuda.synchronize()
        started = monotonic()
        total = 0.0
        for k in range(8):
            batch = collate_one([rows[(step * 8 + k) % len(rows)]])
            batch = {key: val.cuda() if isinstance(val, torch.Tensor) else val for key, val in batch.items()}
            labels = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = answer_loss(model(**batch), labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("The fast training path produced non-finite loss")
            (loss / 8).backward()
            total += loss.item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(json.dumps({"update": step + 1, "seconds": monotonic() - started, "loss": total / 8,
                          "peak_gib": torch.cuda.max_memory_allocated() / 2**30}), flush=True)
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    model.eval().bfloat16()
    model.config.text_config.use_cache = True
    row = rows[0]
    prompt = row["input_ids"][row["labels"] == -100].unsqueeze(0).cuda()
    with torch.inference_mode():
        result = model.generate(prompt, attention_mask=torch.ones_like(prompt),
                                eos_token_id=[end, tokenizer.eos_token_id],
                                pad_token_id=tokenizer.pad_token_id, max_new_tokens=4, use_cache=True)
    torch.cuda.synchronize()
    if result.shape[1] <= prompt.shape[1]:
        raise RuntimeError("The fast generation path returned no new token")
    print("Fast path passed forward, backward, optimizer, and cached generation.", flush=True)


if __name__ == "__main__":
    main()
