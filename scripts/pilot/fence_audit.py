"""Audit saved whole-proof attempts of one SFT student for a fault between generation and the Lean verdict.

Usage: python3 -I fence_audit.py <student> <tokenizer folder> <SFT rows> <attempt rows>[:N] [<attempt rows>[:N] ...]

<tokenizer folder>  holds vocab.json and tokenizer_config.json of the student.
<SFT rows>          the sft-train.jsonl of the student (token ids of each training target).
<attempt rows>      saved rows of episode(): stage-a.jsonl, attempts.jsonl or episodes.jsonl. ":N" reads the first N rows.

The script reads files only. It loads no model and starts no Lean process. It prints, for the attempt rows:
the forced fence tokens and the number of SFT rows in which these tokens follow the reasoning delimiter; the Lean
statuses; the rejections with no Lean error message; the Lean calls for each attempt; the matches of the verifier's own
forbidden-construct filter; the stops by the parser guard; the rows whose saved proof equals the fenced text; the rows
whose saved text equals an independent decoding of the saved token ids; the form of the thoughts and the proofs
next to the form of the SFT targets; the first word of the outline and of the proof for each seed; the prompt tokens
that all SFT rows share next to the prompt tokens of the attempts; and the form of the theorem statements. The screen
sets the same seed before each theorem, so a first word that depends on the seed shows attempts that are not independent.

Peak memory: the attempt rows and the SFT rows in RAM, below 100 MB for 432 attempts and 576 SFT rows.
"""

from collections import Counter
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True  # The script reads files only: it leaves no cache file next to the verifier.
sys.path.insert(0, str(Path(__file__).parent / "lean"))
import verify  # noqa: E402  The verifier's own FORBIDDEN pattern and comment stripper. Importing it starts no process.

LABEL = "Lean proof plan: "
OPENING = "```lean\n"


def byte_table():
    """The byte-level BPE alphabet of GPT-2: one printable character for each byte."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    codes, extra = keep[:], 0
    for byte in range(256):
        if byte not in keep:
            keep.append(byte)
            codes.append(256 + extra)
            extra += 1
    return {chr(code): byte for byte, code in zip(keep, codes)}


class Vocab:
    """Decode token ids with the vocabulary file alone. Both students use a byte-level BPE vocabulary."""

    def __init__(self, folder):
        self.tokens = {index: token for token, index in json.loads((folder / "vocab.json").read_text()).items()}
        added = json.loads((folder / "tokenizer_config.json").read_text())["added_tokens_decoder"]
        self.special = {int(index): entry["content"] for index, entry in added.items()}
        self.bytes = byte_table()

    def pieces(self, ids):
        return [self.decode([index]) for index in ids]

    def decode(self, ids):
        out, data = [], b""
        for index in ids:
            if index in self.special:
                out += [data.decode("utf-8", errors="replace"), self.special[index]]
                data = b""
            else:
                data += bytes(self.bytes[char] for char in self.tokens[index])
        return "".join(out) + data.decode("utf-8", errors="replace")


def read_rows(spec):
    path, _, limit = spec.partition(":")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return rows[:int(limit)] if limit else rows


def first_line(body):
    return next((line for line in body.splitlines() if line.strip()), "")


def column(body):
    return len(first_line(body)) - len(first_line(body).lstrip())


def first_word(text):
    return (text.split() or [""])[0]


def after_delimiter(target, delimiter, width):
    start = target.index(delimiter) + 1
    return tuple(target[start:start + width])


def shared_length(sequences):
    """The number of leading tokens that all sequences share."""
    length = 0
    for column in zip(*sequences):
        if len(set(column)) != 1:
            break
        length += 1
    return length


def statement_form(prompt):
    """Where the binders of the theorem are: before the colon, or after it in a statement that starts with a quantifier."""
    statement = prompt.split("theorem pilot", 1)[1].lstrip()
    if not statement.startswith(":"):
        return "binders before the colon"
    return "colon, then a universal quantifier" if statement[1:].lstrip().startswith("∀") else "colon, then another statement"


def thought_text(vocab, row):
    length = row["thought_sampled"] + len(row["forced_closure_positions"])
    return vocab.decode(row["context_ids"][len(row["context_ids"]) - length:])


def main():
    student, folder, sft_path, *specs = sys.argv[1:]
    vocab = Vocab(Path(folder))
    sft = read_rows(sft_path)
    rows = [row for spec in specs for row in read_rows(spec)]
    delimiter, = [index for index, token in vocab.special.items() if token == "</think>"]
    print(f"student {student}: {len(rows)} attempts from {len(specs)} file(s), {len(sft)} SFT rows, delimiter id {delimiter}")

    for ids, count in Counter(tuple(row["generation"]["prefix_token_ids"]) for row in rows).items():
        held = sum(after_delimiter(row["target_tokens"], delimiter, len(ids)) == ids for row in sft)
        print(f"forced tokens {vocab.pieces(ids)} ids {list(ids)}: {count} of {len(rows)} attempts;"
              f" they follow the delimiter in {held} of {len(sft)} SFT rows")
    for ids, count in Counter(after_delimiter(row["target_tokens"], delimiter, 5) for row in sft).most_common(3):
        print(f"SFT rows: the five tokens after the delimiter are {vocab.pieces(ids)} ids {list(ids)} in {count} of {len(sft)}")
    firsts = Counter(tuple(row["generation"]["suffix_token_ids"][:1]) for row in rows).most_common(3)
    print("first sampled proof token:", [(vocab.pieces(ids), count) for ids, count in firsts])

    verdicts = [row["verdict"] for row in rows]
    print("Lean statuses:", dict(Counter(verdict["status"] for verdict in verdicts)))
    print("rejections with no Lean error message:",
          sum(verdict["status"] == "rejected" and not verdict.get("first_error") for verdict in verdicts))
    print("Lean calls for each attempt:", dict(Counter(verdict["lean_calls"] for verdict in verdicts)))
    print("forbidden-construct filter matches:",
          sum(bool(verify.FORBIDDEN.search(verify.lean_code(row["body"]))) for row in rows))
    print("stops by the parser guard:",
          sum("PILOT_EXTRA_COMMAND" in json.dumps(verdict) or "TARGET_PRESENT" in json.dumps(verdict) for verdict in verdicts))
    print("attempts with an introN error:", sum("introN" in (verdict.get("first_error") or "") for verdict in verdicts))
    print("attempts at the proof cap:", sum(bool(row["proof_cap_hit"]) for row in rows))

    fenced = decoded = 0
    for row in rows:
        text, generation = row["generation"]["text"], row["generation"]
        start = text.find(OPENING)
        fenced += start >= 0 and text[start + len(OPENING):].split("```")[0].rstrip() == row["body"]
        tail = generation["suffix_token_ids"]
        if tail and vocab.special.get(tail[-1]) in ("<|endoftext|>", "<|im_end|>"):
            tail = tail[:-1]
        decoded += "</think>" + vocab.decode(generation["prefix_token_ids"] + tail) == text
    print(f"saved proof equals the fenced text: {fenced} of {len(rows)}")
    print(f"saved text equals an independent decoding of the saved token ids: {decoded} of {len(rows)}")

    thoughts = [thought_text(vocab, row) for row in rows]
    targets = [vocab.decode(row["target_tokens"]) for row in sft]
    outlines = [target.split("\n</think>")[0] for target in targets]
    bodies = [target.split(OPENING, 1)[1].split("```")[0] for target in targets]
    print(f"thoughts that start with the SFT label: {sum(thought.startswith(LABEL) for thought in thoughts)} of {len(rows)}")
    print("first word of the outline, attempts:", Counter(first_word(thought.removeprefix(LABEL)) for thought in thoughts).most_common(5))
    print("first word of the outline, SFT rows:", Counter(first_word(outline.removeprefix(LABEL)) for outline in outlines).most_common(5))
    print("column of the first proof line, attempts:", dict(Counter(column(row["body"]) for row in rows)))
    print("column of the first proof line, SFT rows:", dict(Counter(column(body) for body in bodies)))
    print("first word of the proof, attempts:", Counter(first_word(first_line(row["body"])) for row in rows).most_common(6))
    print("first word of the proof, SFT rows:", Counter(first_word(first_line(body)) for body in bodies).most_common(6))
    trained = [row["prefix_tokens"] for row in sft]
    asked = [row["context_ids"][:len(row["context_ids"]) - row["thought_sampled"] - len(row["forced_closure_positions"])]
             for row in rows]
    head, tail = shared_length(trained), shared_length([prompt[::-1] for prompt in trained])
    print(f"prompt tokens: the SFT prompts share the first {head} and the last {tail} tokens; attempts with the same first"
          f" tokens: {sum(prompt[:head] == trained[0][:head] for prompt in asked)} of {len(rows)}; with the same last tokens:"
          f" {sum(prompt[-tail:] == trained[0][-tail:] for prompt in asked)} of {len(rows)}")
    print("statement form, SFT rows:", dict(Counter(statement_form(vocab.decode(prompt)) for prompt in trained)))
    print("statement form, theorems of the attempts:",
          dict(Counter(statement_form(prompt) for prompt in {row["id"]: row["prompt"] for row in rows}.values())))
    for seed in sorted({row["seed"] for row in rows}):
        part = [(row, thought) for row, thought in zip(rows, thoughts) if row["seed"] == seed]
        print(f"seed {seed}, {len(part)} attempts: first word of the outline:",
              Counter(first_word(thought.removeprefix(LABEL)) for _, thought in part).most_common(4),
              "| first word of the proof:", Counter(first_word(first_line(row["body"])) for row, _ in part).most_common(4))


if __name__ == "__main__":
    main()
