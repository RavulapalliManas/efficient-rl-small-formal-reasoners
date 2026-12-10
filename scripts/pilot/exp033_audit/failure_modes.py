"""Sort the first Lean error of saved EXP-033 attempts into failure modes.

Usage: python failure_modes.py ARM_NAME attempts.jsonl [ARM_NAME attempts.jsonl ...]

Reads each attempts.jsonl (one JSON row per attempt) and prints, per arm:
counts per failure mode, cap hits, repeated-line proofs, and the first error line.
The modes come from keyword rules on the first Lean error text. They are a rough
sort, not a validated classifier: the 'other' bucket and two examples per mode are
printed so a reader can check the rules by hand.
Memory: one arm file at a time, a few MB.
"""
import collections
import json
import statistics
import sys

RULES = [  # first match wins; order matters
    ("invented name", ("unknown identifier", "unknown constant", "unknown namespace")),
    ("intro: no binder", ("introN", "insufficient number of binders")),
    ("type mismatch", ("type mismatch", "numerals are data", "expected to have type")),
    ("parse error", ("unexpected token", "unexpected identifier", "unterminated", "unknown tactic")),
    ("linarith/omega/nlinarith failed", ("linarith failed", "omega could not", "nlinarith failed")),
    ("simp/norm_num made no progress", ("simp made no progress", "norm_num failed", "failed to simplify")),
    ("rewrite failed", ("rewrite' failed", "did not find instance of the pattern", "motive is not type correct")),
    ("unsolved goals", ("unsolved goals",)),
    ("other tactic failure", ("failed",)),
]


def mode(error: str) -> str:
    if not error:
        return "no error text"
    for name, keys in RULES:
        if any(k in error for k in keys):
            return name
    return "other"


def repeated(body: str) -> bool:
    lines = [x.strip() for x in body.split("\n") if x.strip()]
    return len(lines) >= 6 and len(set(lines)) <= len(lines) / 2


def main(pairs):
    for arm, path in pairs:
        rows = [json.loads(line) for line in open(path)]
        modes = collections.Counter()
        examples = collections.defaultdict(list)
        for r in rows:
            v = r["verdict"]
            m = "accepted" if v["status"] == "accepted" else mode(v.get("first_error") or "")
            modes[m] += 1
            if len(examples[m]) < 2:
                examples[m].append((r["id"], v.get("first_error_body_line"), (v.get("first_error") or "")[:160].replace("\n", " ")))
        lines = [r["verdict"].get("first_error_body_line") for r in rows]
        lines = [x for x in lines if x is not None]
        print(f"== {arm}: n={len(rows)}")
        for m, c in modes.most_common():
            print(f"  {c:4d}  {m}")
        print(f"  proof cap hit: {sum(bool(r.get('proof_cap_hit')) for r in rows)}")
        print(f"  repeated-line proofs (>=6 lines, at most half distinct): {sum(repeated(r['body']) for r in rows)}")
        print(f"  first error on body line 1: {sum(1 for x in lines if x <= 1)}; median line {statistics.median(lines)}")
        for m, ex in examples.items():
            for e in ex:
                print(f"    [{m}] {e[0]} line {e[1]}: {e[2]}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(list(zip(a[0::2], a[1::2])))
