"""Share of attempts whose thought is the most frequent thought text of the SFT rows, for each saved arm. No model runs."""
import collections, json, sys
from tokenizers import Tokenizer
B = sys.argv[1]
C = collections.Counter
MODELS = {"qwen": (248069, f"{B}/sftrows/qwen-sft-train.jsonl", f"{B}/tok/qwen/tokenizer.json",
                   [("screen divisibility", f"{B}/screen/qwen/divisibility/stage-a.jsonl"), ("screen gcd", f"{B}/screen/qwen/gcd/stage-a.jsonl"),
                    ("screen congruences", f"{B}/screen/qwen/congruences/stage-a.jsonl"),
                    ("in_sample_greedy", f"{B}/controls/qwen-in_sample_greedy/attempts.jsonl")]),
          "ouro": (4, f"{B}/sftrows/ouro-sft-train.jsonl", f"{B}/tok/ouro/tokenizer.json",
                   [("screen gcd", f"{B}/final/ouro-gcd/stage-a.jsonl"),
                    ("fresh_gcd_sft_fence", f"{B}/controls/ouro-fresh_gcd_sft_fence/attempts.jsonl")])}
for model, (D, sft_path, tok_path, arms) in MODELS.items():
    tok = Tokenizer.from_file(tok_path)
    sft = [json.loads(l) for l in open(sft_path)]
    thoughts = C(tok.decode(r["target_tokens"][:r["target_tokens"].index(D)], skip_special_tokens=False) for r in sft)
    (generic, count), = thoughts.most_common(1)
    lens = sorted(r["target_tokens"].index(D) for r in sft)
    print(f"{model}: SFT rows {len(sft)} | distinct thought texts {len(thoughts)} | most frequent: {count} rows {generic!r}")
    print(f"   SFT thought tokens: min {lens[0]} median {lens[len(lens) // 2]} max {lens[-1]}")
    for name, path in arms:
        rows = [json.loads(l) for l in open(path)]
        same = other = no_delimiter = 0
        glens = []
        for r in rows:
            start = min(r["sampled_positions"])
            ids = r["sequence"][start:start + r["thought_sampled"]]
            glens.append(len(ids))
            if D not in ids:
                no_delimiter += 1
                continue
            text = tok.decode(ids[:ids.index(D)], skip_special_tokens=False)
            same += text == generic
            other += text != generic
        glens.sort()
        print(f"   {name}: attempts {len(rows)} | thought equals the most frequent SFT thought: {same} | other thought: {other} | no delimiter: {no_delimiter}"
              f" | thought tokens min {glens[0]} median {glens[len(glens) // 2]} max {glens[-1]}")
