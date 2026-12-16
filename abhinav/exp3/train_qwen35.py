#!/usr/bin/env python3
"""Text-only next-move SFT starting from the raw Qwen3.5-0.8B weights."""
import argparse
from array import array
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import Dataset, Subset
from transformers import AutoModelForMultimodalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

SEED = 20261201
MAX_LENGTH = 2048
MAX_ANSWER = 256
ACCUMULATE = 8


class ProofRows(Dataset):
    def __init__(self, path, tokenizer, turn_end):
        self.examples = []
        self.dropped = 0
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                prompt, completion = row["messages"]
                if (prompt["role"], completion["role"]) != ("user", "assistant"):
                    raise ValueError(f"Unexpected chat row for {row['proof_id']}")
                prefix = tokenizer.apply_chat_template(
                    [prompt], add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=False
                )
                # Tokenize the answer independently so the prefix agrees exactly with generation.
                answer = tokenizer(completion["content"], add_special_tokens=False)["input_ids"] + [turn_end]
                if len(answer) > MAX_ANSWER or len(prefix) + len(answer) >= MAX_LENGTH:
                    self.dropped += 1
                    continue
                self.examples.append((array("i", prefix + answer), len(prefix)))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        tokens, prompt_length = self.examples[index]
        ids = torch.tensor(tokens, dtype=torch.long)
        labels = ids.clone()
        labels[:prompt_length] = -100
        return {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids),
                "logits_to_keep": len(tokens) - prompt_length + 1}


def collate_one(rows):
    # With batch size one, each answer can have its own logit length.
    row, = rows
    return {key: value if key == "logits_to_keep" else value.unsqueeze(0)
            for key, value in row.items()}


def answer_loss(outputs, labels, num_items_in_batch=None):
    # Include the last prompt position, which predicts the first answer token.
    # The last answer position has no following target.
    logits = outputs.logits[:, :-1, :].float()
    targets = labels[:, -logits.shape[1]:]
    mode = "sum" if num_items_in_batch is not None else "mean"
    loss = cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction=mode)
    return loss / num_items_in_batch if num_items_in_batch is not None else loss


class Checkpoints(TrainerCallback):
    def __init__(self, total_steps):
        self.steps = {math.ceil(total_steps * fraction / 100) for fraction in (25, 50, 75)}

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            name = f"checkpoint-{state.global_step}"
            source = Path(args.output_dir) / name
            target = source.parent.parent / "milestones" / name
            temporary = target.with_suffix(".tmp")
            shutil.copytree(source, temporary, copy_function=os.link,
                            ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt",
                                                          "rng_state*.pth", "trainer_state.json"))
            temporary.rename(target)
        return control


def load_model(path):
    model = AutoModelForMultimodalLM.from_pretrained(path, dtype=torch.float32, local_files_only=True)
    # No images enter this experiment. Freeze the vision encoder and let the text weights learn.
    model.model.visual.requires_grad_(False)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Full checkpoint from this output directory")
    options = parser.parse_args()
    output = options.output
    if options.resume:
        if options.resume.parent.resolve() != (output / "training").resolve():
            parser.error("--resume checkpoint must be inside this output's training directory")
        for name in ("optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth"):
            if not (options.resume / name).is_file():
                parser.error(f"--resume checkpoint is missing {name}")
        if not (options.resume / "model.safetensors").is_file() and not (
            options.resume / "model.safetensors.index.json"
        ).is_file():
            parser.error("--resume checkpoint is missing model weights")
    else:
        output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(options.model, local_files_only=True)
    turn_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if tokenizer.convert_ids_to_tokens(turn_end) != "<|im_end|>":
        raise ValueError("The checkpoint does not have the Qwen chat turn delimiter")
    files = {split: options.data / name for split, name in
             (("train", "sft_train.jsonl"), ("loss_check", "sft_val.jsonl"))}
    rows = {split: ProofRows(path, tokenizer, turn_end) for split, path in files.items()}
    if not all(rows.values()):
        raise ValueError("Both training and loss-check data must have usable examples")
    sizes = {split: {"kept": len(dataset), "dropped": dataset.dropped}
             for split, dataset in rows.items()}
    print(json.dumps({"tokenized_rows": sizes}), flush=True)
    hashes = {}
    for split, path in files.items():
        with path.open("rb") as stream:
            hashes[split] = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = {"data_sha256": hashes, "row_counts": sizes, "starting_model": str(options.model.resolve()),
                "seed": SEED, "max_length": MAX_LENGTH, "max_answer": MAX_ANSWER,
                "gradient_accumulation": ACCUMULATE}
    training_inputs = output / "inputs.json"
    if options.resume:
        if json.loads(training_inputs.read_text()) != identity:
            raise RuntimeError("Checkpoint inputs differ from the new inputs")
    else:
        training_inputs.write_text(json.dumps(identity, indent=2) + "\n")

    def settings(path, *, save_strategy="steps", **kwargs):
        return TrainingArguments(
            output_dir=str(path), seed=SEED, data_seed=SEED, learning_rate=1e-5, lr_scheduler_type="cosine",
            num_train_epochs=1, per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=ACCUMULATE, bf16=True, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy=save_strategy,
            save_steps=500, save_total_limit=2, logging_steps=50, logging_first_step=True, report_to="none",
            label_names=["labels"], dataloader_num_workers=0, **kwargs,
        )

    if not options.resume:
        # Test backward and optimizer updates on long rows before starting full training.
        longest = sorted(range(len(rows["train"])), key=lambda i: len(rows["train"].examples[i][0]), reverse=True)
        check = Trainer(model=load_model(options.model), args=settings(output / "smoke", max_steps=2, save_strategy="no"),
                        train_dataset=Subset(rows["train"], longest[:2 * ACCUMULATE]),
                        data_collator=collate_one, compute_loss_func=answer_loss)
        smoke = check.train()
        if not math.isfinite(smoke.training_loss):
            raise RuntimeError("Long-row SFT preflight produced non-finite loss")
        print(json.dumps({"preflight_loss": smoke.training_loss,
                          "preflight_seconds": smoke.metrics["train_runtime"],
                          "preflight_peak_gib": torch.cuda.max_memory_allocated() / 2**30}), flush=True)
        del check
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Load the original checkpoint again so the preflight doesn't affect the result.
    total_steps = math.ceil(len(rows["train"]) / ACCUMULATE)
    trainer = Trainer(model=load_model(options.model), args=settings(output / "training", eval_strategy="epoch"),
                      train_dataset=rows["train"], eval_dataset=rows["loss_check"], processing_class=tokenizer,
                      callbacks=[Checkpoints(total_steps)], data_collator=collate_one,
                      compute_loss_func=answer_loss)
    result = trainer.train(resume_from_checkpoint=str(options.resume) if options.resume else None)
    if not math.isfinite(result.training_loss) or trainer.state.global_step != total_steps:
        raise RuntimeError("Training did not complete the expected schedule")
    trainer.save_model(str(output / "final"))
    tokenizer.save_pretrained(str(output / "final"))
    receipt = {**identity, "steps": trainer.state.global_step,
               "metrics": result.metrics, "log_history": trainer.state.log_history,
               "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}
    (output / "run.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
