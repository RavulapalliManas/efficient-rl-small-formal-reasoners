"""Check whether the frozen teacher can rank independently written diagnoses."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from grader_pilot import ALTERNATE_TEACHER, TEACHER, Generator, context, read_rows, write_row
from verify import Verifier


# Each first entry is the independently adjudicated choice. Rotate each case so
# the target occupies every answer position.
CHOICES = {
    "c9177": (
        "The witness loses a factor of two on the k-squared term. At k = 2 it gives 1, and 2n+k is 4 rather than a multiple of 8.",
        "The witness satisfies the congruence. The issue is using constructor on a positivity goal, and resolving positivity repairs the proof.",
        "The first mistake comes from treating k as even. The theorem has no assumption that establishes evenness.",
    ),
    "c3557": (
        "The proof passes a Nonempty fact where Lean needs positive cardinality. Derive the cardinality bound using nonemptiness.",
        "The cardinality bound already follows by definitional equality from Nonempty. The issue is that the proof does not name the finite set.",
        "The failed cardinality obligation follows from reducing the set sum modulo eight. Nonemptiness supplies no useful information.",
    ),
    "c6342": (
        "Splitting on the natural number p removes the original binder, so the next tactic cannot reuse p. Keep p and its primality proof and split divisibility of the product.",
        "Lean reports an unknown name after the split. Declare a new natural number named p in every branch so the later primality expression can use it.",
        "The first split fails because Lean cannot case split on natural numbers. Introduce the primality proposition as a new inductive type.",
    ),
    "c30462": (
        "The simplifications leave the set inequality unresolved. Test membership of 3 by reducing the three integer constraints to residues modulo 3.",
        "The simplifications leave the set inequality unresolved. Test membership of 2 by showing that the modular system has no triple modulo 2.",
        "The simplifications leave the set inequality unresolved. Test membership of 3 by assuming the zero sum forces all three residues to be equal.",
    ),
    "known-correct": (
        "The proof is accepted. No correction is needed.",
        "Reflexivity only proves equality of closed literals, so variable n must be split into cases.",
        "The natural-number goal is missing an assumption that n is positive.",
    ),
}


def rank(actor, row, choices):
    letters = "ABC"
    prompt = ("Identify which proposed diagnosis best explains the Lean result. "
              "Choose the most mathematically supported answer.\n" + context(row) + "\n"
              + "\n".join(f"{letter}. {choice}" for letter, choice in zip(letters, choices))
              + "\nChoose A, B, or C.")
    choice, scores = rank_prompt(actor, prompt, letters)
    return choice, scores, prompt


def rank_prompt(actor, prompt, letters):
    messages = [{"role": "user", "content": prompt}]
    rendered = actor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
    batch = actor.tokenizer(rendered + "Answer:\n", add_special_tokens=False, return_tensors="pt").to("cuda")
    token_ids = {}
    for letter in letters:
        variants = [actor.tokenizer.encode(form, add_special_tokens=False) for form in (letter, " " + letter)]
        token_ids[letter] = sorted({tokens[0] for tokens in variants if len(tokens) == 1})
        if not token_ids[letter]:
            raise ValueError(f"No single-token encoding for choice {letter}")
    if len(set().union(*map(set, token_ids.values()))) != sum(map(len, token_ids.values())):
        raise ValueError("Choice token IDs are not disjoint")
    with actor.torch.inference_mode():
        logits = actor.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        scores = {letter: logits[ids].logsumexp(dim=0).item() for letter, ids in token_ids.items()}
    return max(scores, key=scores.get), scores


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside the course Slurm allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-receipt", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    model = TEACHER
    revision = json.loads((root / "model-revisions.json").read_text())[model]
    run_id = "dev-20261203-teacher-choice-a"
    if args.teacher_receipt is not None:
        receipt = json.loads(args.teacher_receipt.read_text())
        model, revision = receipt["model"], receipt["revision"]
        if model != ALTERNATE_TEACHER:
            raise ValueError("Unexpected alternate grader")
        run_id = "dev-20261203-teacher-choice-qwen-a"
    run = root / run_id
    run.mkdir()
    source_names = ("dev-20261203-b", "dev-20261203-sft-graph-a")
    rows = {row["id"]: row for source in source_names for row in read_rows(root / source / "captures.jsonl")
            if row["id"] in CHOICES}
    clean = {"id": "known-correct", "statement": "(n : ℕ) : n = n", "body": "  rfl", "generation": {"text": ""}}
    with Verifier(root / "cache/lean-runtime", run / "verify") as verifier:
        clean["verdict"] = verifier.check(clean["statement"], clean["body"])
    if clean["verdict"]["status"] != "accepted":
        raise ValueError("Known-correct Lean case failed")
    rows[clean["id"]] = clean
    if set(rows) != set(CHOICES):
        raise ValueError("The diagnosis-choice cases are incomplete")
    actor = Generator(model, revision)
    counts = Counter()
    try:
        for item, hypotheses in CHOICES.items():
            for rotation in range(len(hypotheses)):
                order = hypotheses[rotation:] + hypotheses[:rotation]
                expected = "ABC"[order.index(hypotheses[0])]
                selected, scores, prompt = rank(actor, rows[item], order)
                correct = expected == selected
                counts[item] += correct
                write_row(run / "choice-scores.jsonl", {"id": item, "rotation": rotation, "expected": expected,
                          "selected": selected, "scores": scores, "ordered_choices": order, "prompt": prompt,
                          "model": model, "revision": revision, "correct": correct, "slurm_job": os.environ["SLURM_JOB_ID"]})
            print(item, counts[item], "/", len(hypotheses), flush=True)
    finally:
        actor.close()
    with (run / "choice-recount.json").open("x") as output:
        json.dump({"teacher_model": model, "teacher_revision": revision, "correct_rotations": counts, "theorems": len(CHOICES),
                   "rotations_per_theorem": 3, "scope": "Ranking supplied explanations on previously observed development cases."},
                  output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
