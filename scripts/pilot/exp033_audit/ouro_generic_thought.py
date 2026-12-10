"""First word and length of the SFT proofs that follow the generic thought text, against the other SFT rows. No model runs."""
import collections, json, sys
from tokenizers import Tokenizer
B = sys.argv[1]
C = collections.Counter
tok = Tokenizer.from_file(f"{B}/tok/ouro/tokenizer.json")
sft = [json.loads(l) for l in open(f"{B}/sftrows/ouro-sft-train.jsonl")]
D = 4
GENERIC = "Lean proof plan: Use the hypotheses to close the stated goal.\n"
parts = {"generic": [], "other": []}
for r in sft:
    t = r["target_tokens"]
    cut = t.index(D)
    thought = tok.decode(t[:cut], skip_special_tokens=False)
    body = tok.decode(t[cut + 1:], skip_special_tokens=False)
    lines = [l for l in body.split("\n") if l.strip() and not l.strip().startswith("```")]
    parts["generic" if thought == GENERIC else "other"].append((lines[0].split()[0] if lines else "<empty>", len(t) - cut - 1, r["band"], r["concept"]))
for name, rows in parts.items():
    n = sorted(x[1] for x in rows)
    print(name, "| rows", len(rows), "| proof tokens min", n[0], "median", n[len(n) // 2], "max", n[-1])
    print("   first word:", C(x[0] for x in rows).most_common(8))
    print("   band:", dict(C(x[2] for x in rows)))
    print("   concept:", dict(C(x[3] for x in rows)))
