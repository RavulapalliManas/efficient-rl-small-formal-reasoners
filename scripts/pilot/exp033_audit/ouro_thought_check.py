"""Compare the generated Ouro thought text with the thought text of its SFT rows. No model runs."""
import collections, json, sys
from tokenizers import Tokenizer
B = sys.argv[1]
C = collections.Counter
tok = Tokenizer.from_file(f"{B}/tok/ouro/tokenizer.json")
sft = [json.loads(l) for l in open(f"{B}/sftrows/ouro-sft-train.jsonl")]
print("Ouro SFT rows:", len(sft), "| keys:", sorted(sft[0]))
D = 4
lens = sorted(r["target_tokens"].index(D) for r in sft)
print("SFT thought tokens before the delimiter: min", lens[0], "median", lens[len(lens) // 2], "max", lens[-1])
texts = C(tok.decode(r["target_tokens"][:r["target_tokens"].index(D)], skip_special_tokens=False) for r in sft)
print("distinct SFT thought texts:", len(texts))
for text, n in texts.most_common(3):
    print("  ", n, repr(text[:200]))
rows = [json.loads(l) for l in open(f"{B}/controls/ouro-fresh_gcd_sft_fence/attempts.jsonl")]
gen = C()
for r in rows:
    start = min(r["sampled_positions"])
    gen[(r["seed"], tok.decode(r["sequence"][start:start + r["thought_sampled"]], skip_special_tokens=False))] += 1
print("distinct generated thought texts:", len(gen))
for (seed, text), n in gen.most_common(6):
    print("  ", seed, n, repr(text[:200]))
first = C()
for r in sft:
    t = r["target_tokens"]
    body = tok.decode(t[t.index(D) + 1:], skip_special_tokens=False)
    lines = [l for l in body.split("\n") if l.strip() and not l.strip().startswith("```")]
    first[lines[0].split()[0] if lines else "<empty>"] += 1
print("first word of the SFT proofs (top 10 of", len(sft), "):", first.most_common(10))
