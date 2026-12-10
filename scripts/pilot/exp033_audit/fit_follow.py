"""Compare each greedy in-sample attempt with the SFT row of the same theorem.

Reads: the attempt rows of one arm and the SFT row file (token ids in both).
Prints: prompt equality, the length of the common prefix of the generated tokens
and the SFT target tokens, and exact copies. No model runs. Peak memory: the two
files in RAM (about 9 MB and 2 MB of JSON).
"""
import json
import statistics
import sys

attempts_path, sft_path, delimiter = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(line) for line in open(attempts_path)]
sft = {}
for line in open(sft_path):
    r = json.loads(line)
    assert r["id"] not in sft, "one SFT row for each theorem is assumed"
    sft[r["id"]] = r


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


out = []
for r in rows:
    s = sft[r["id"]]
    start = min(r["sampled_positions"])
    prompt = r["sequence"][:start]
    generated = r["sequence"][start:]
    target = s["target_tokens"]
    d_t = target.index(delimiter)
    thought_target = target[: d_t + 1]
    d_g = generated.index(delimiter) if delimiter in generated else None
    thought_generated = generated[: d_g + 1] if d_g is not None else generated
    out.append(
        {
            "id": r["id"],
            "band": r["band"],
            "concept": r["concept"],
            "verdict": r["verdict"]["status"],
            "cap": r["proof_cap_hit"],
            "prompt_equal": prompt == s["prefix_tokens"],
            "prompt_len": len(prompt),
            "target_len": len(target),
            "generated_len": len(generated),
            "lcp_all": common_prefix(generated, target),
            "thought_target_len": len(thought_target),
            "thought_generated_len": len(thought_generated),
            "lcp_thought": common_prefix(thought_generated, thought_target),
            "thought_equal": thought_generated == thought_target,
            "all_equal": generated == target,
        }
    )

n = len(out)
print("attempt rows:", n, "| SFT rows:", len(sft))
print("prompt tokens equal to the SFT prompt tokens:", sum(o["prompt_equal"] for o in out), "of", n)
print("generated tokens equal to the SFT target (exact copy):", sum(o["all_equal"] for o in out), "of", n)
print("thought equal to the SFT thought:", sum(o["thought_equal"] for o in out), "of", n)
lcp = [o["lcp_all"] for o in out]
frac = [o["lcp_all"] / o["target_len"] for o in out]
print("common prefix with the SFT target, tokens: min", min(lcp), "median", statistics.median(lcp), "mean", round(statistics.mean(lcp), 2), "max", max(lcp))
print("common prefix over target length: median", round(statistics.median(frac), 4), "mean", round(statistics.mean(frac), 4), "max", round(max(frac), 4))
for bound in (0, 1, 2, 5, 10, 20):
    print(f"  rows with a common prefix of at most {bound} tokens:", sum(v <= bound for v in lcp))
lt = [o["lcp_thought"] for o in out]
print("thought: common prefix tokens: min", min(lt), "median", statistics.median(lt), "max", max(lt), "| SFT thought length median", statistics.median(o["thought_target_len"] for o in out), "| generated thought length median", statistics.median(o["thought_generated_len"] for o in out))
print("target length by band (median):", {b: statistics.median(o["target_len"] for o in out if o["band"] == b) for b in ("short", "middle", "long")})
print("accepted rows:", [(o["id"], o["lcp_all"], o["target_len"], o["generated_len"], o["all_equal"]) for o in out if o["verdict"] == "accepted"])
json.dump(out, open(sys.argv[4], "w"))
