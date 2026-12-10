import collections, json, sys
from tokenizers import Tokenizer
B = sys.argv[1]
GENERIC = "Lean proof plan: Use the hypotheses to close the stated goal.\n"
for model, D in (("ouro", 4), ("qwen", 248069)):
    tok = Tokenizer.from_file(f"{B}/tok/{model}/tokenizer.json")
    first = {"generic": collections.Counter(), "other": collections.Counter()}
    for line in open(f"{B}/sftrows/{model}-sft-train.jsonl"):
        t = json.loads(line)["target_tokens"]
        cut = t.index(D)
        thought = tok.decode(t[:cut], skip_special_tokens=False)
        body = tok.decode(t[cut + 1:], skip_special_tokens=False)
        lines = [l for l in body.split("\n") if l.strip() and not l.strip().startswith("```")]
        first["generic" if thought == GENERIC else "other"][lines[0].split()[0] if lines else "<empty>"] += 1
    for name, c in first.items():
        print(model, name, "rows", sum(c.values()), "| have:", c["have"], "| top:", c.most_common(4))
