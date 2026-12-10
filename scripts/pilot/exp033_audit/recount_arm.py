"""Recount one control arm from its saved rows and compare with its summary. No model runs."""
import collections
import hashlib
import json
import sys

from tokenizers import Tokenizer

arm_dir, cases_path, sft_path, tok_path, delimiter = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
raw = open(f"{arm_dir}/attempts.jsonl", "rb").read()
summary = json.load(open(f"{arm_dir}/summary.json"))
rows = [json.loads(l) for l in raw.decode().splitlines()]
tok = Tokenizer.from_file(tok_path)
IM_END, EOT = tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")
cases = {c["id"]: c for c in json.load(open(cases_path))["cases"]}
sft = {json.loads(l)["id"]: json.loads(l) for l in open(sft_path)}

print("sha256 of the rows equals the summary:", hashlib.sha256(raw).hexdigest() == summary["attempts_sha256"])
print("attempts:", len(rows), "| groups:", len({r["group"] for r in rows}), "| ids:", len({r["id"] for r in rows}), "| summary:", summary["attempts"], summary["groups"])
print("verdicts:", dict(collections.Counter(r["verdict"]["status"] for r in rows)), "| summary:", summary["verdicts"])
print("proof caps:", sum(bool(r["proof_cap_hit"]) for r in rows), "| summary:", summary["proof_caps"])
ts = collections.Counter(r["thought_sampled"] for r in rows)
print("largest thought lengths:", sorted(ts.items())[-4:], "| summary thought caps:", summary["thought_caps"])
print("sampled tokens:", sum(len(r["sampled_positions"]) for r in rows), "| summary:", summary["sampled_tokens"])
print("generation seconds:", round(sum(r["generation_seconds"] for r in rows), 1), "| summary:", round(summary["generation_seconds"], 1))
print("Lean calls:", sum(r["verdict"]["lean_calls"] for r in rows), "| summary:", summary["lean_calls"])
print("widest support values:", dict(collections.Counter(r["widest_support"] for r in rows)))
print("seeds:", dict(collections.Counter((r["seed"], r["seed"] == r["sampling_seed"]) for r in rows)))
print("in SFT rows:", sum(r["id"] in sft for r in rows), "| in the case file:", sum(r["id"] in cases for r in rows))
print("statement equals the case statement:", sum(r["statement"] == cases[r["id"]]["statement"] for r in rows))

# Proof tokens against the SFT proof tokens, and the body against the stored reference digest.
proof_equal = body_digest_equal = 0
thought_cap_rows = []
tail = collections.Counter()
for r in rows:
    target = sft[r["id"]]["target_tokens"]
    d = target.index(delimiter)
    sft_proof = target[d + 1 + len(r["generation"]["prefix_token_ids"]):]
    assert target[d + 1 : d + 1 + len(r["generation"]["prefix_token_ids"])] == r["generation"]["prefix_token_ids"]
    suffix = r["generation"]["suffix_token_ids"]
    if IM_END in suffix:
        k = suffix.index(IM_END)
        tail[tok.decode(suffix[k:], skip_special_tokens=False)] += 1
        proof_equal += suffix[: k + 1] == sft_proof
    for form in (r["body"], r["body"] + "\n", r["body"].rstrip("\n")):
        if hashlib.sha256(form.encode()).hexdigest() == cases[r["id"]]["reference_body_sha256"]:
            body_digest_equal += 1
            break
    start = min(r["sampled_positions"])
    gen = r["sequence"][start:]
    if delimiter not in gen[: r["thought_sampled"]]:
        thought_cap_rows.append((r["id"], r["thought_sampled"], r["proof_cap_hit"], r["verdict"]["status"]))
print("proof tokens equal to the SFT proof tokens:", proof_equal, "of", len(rows))
print("body digest equal to the stored reference digest:", body_digest_equal, "of", len(rows))
print("text from the end-of-turn token to the end:", {repr(k): v for k, v in tail.items()})
print("rows with no delimiter in the sampled thought:", thought_cap_rows)

# First Lean error of the rows that end before the cap and are rejected.
ended = [r for r in rows if not r["proof_cap_hit"]]
print("rows that end before the proof cap:", len(ended), dict(collections.Counter(r["verdict"]["status"] for r in ended)))
lines = collections.Counter()
for r in ended:
    if r["verdict"]["status"] != "accepted":
        n = r["verdict"].get("first_error_body_line")
        lines["line 1" if n == 1 else "lines 2 to 3" if n in (2, 3) else "line 4 or later" if n else "no line"] += 1
print("first error line of the rejected rows that end before the cap:", dict(lines))
print("proof tokens of the rows that end before the cap: ", sorted(len(r["generation"]["suffix_token_ids"]) for r in ended))
print("reference tokens of the same rows:", sorted(cases[r["id"]]["reference_tokens"] for r in ended))
