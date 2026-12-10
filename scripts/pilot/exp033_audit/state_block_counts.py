"""Counts for the 14:00 AEDT state block of EXP-033: saved rows only, no model. Run: uv run python -I <this> <pilot> <base>."""
import collections, json, re, statistics, sys, types
from pathlib import Path
from tokenizers import Tokenizer

pilot, B = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(pilot))
sys.modules["verify"] = types.SimpleNamespace(Verifier=None)
sys.modules["student_policy_rl"] = types.SimpleNamespace(FENCE="\n\n```lean\n")
import frozen_student_controls as fsc  # noqa: E402

C = collections.Counter
load = lambda *paths: [json.loads(line) for path in paths for line in open(B / path)]
GENERIC = "Lean proof plan: Use the hypotheses to close the stated goal.\n"


def thought_ids(row):
    start = min(row["sampled_positions"])
    return row["sequence"][start:start + row["thought_sampled"]]


def thought_text(row, tok, delimiter):
    ids = thought_ids(row)
    return tok.decode(ids[:ids.index(delimiter)], skip_special_tokens=False) if delimiter in ids else None


def low_distinct(row):
    """True if fewer than half of the non-empty proof lines are distinct after each number is masked."""
    lines = [re.sub(r"[0-9₀-₉]+", "0", line.strip()) for line in row["body"].split("\n") if line.strip()]
    return len(lines) > 0 and len(set(lines)) / len(lines) < 0.5, len(lines)


ouro_tok = Tokenizer.from_file(str(B / "tok/ouro/tokenizer.json"))
arm = load("controls/ouro-fresh_gcd_sft_fence/attempts.jsonl")
screen = load("final/ouro-gcd/stage-a.jsonl")
print("== Ouro arm fresh_gcd_sft_fence against the stage A rows of job 2504")
print("rows", len(arm), len(screen), "| groups", len({r["group"] for r in arm}), len({r["group"] for r in screen}))
key = lambda r: (r["id"], r["seed"])
screen_by = {key(r): r for r in screen}
print("pairs by (theorem, seed):", sum(key(r) in screen_by for r in arm), "of", len(arm))
print("thought tokens equal in the pair:", sum(thought_ids(r) == thought_ids(screen_by[key(r)]) for r in arm), "of", len(arm))
print("prompt equal in the pair:", sum(r["prompt"] == screen_by[key(r)]["prompt"] for r in arm), "of", len(arm))
print("body equal in the pair:", sum(r["body"] == screen_by[key(r)]["body"] for r in arm), "of", len(arm))
for name, rows in (("arm", arm), ("screen", screen)):
    by_seed = collections.defaultdict(C)
    for r in rows:
        by_seed[r["seed"]][fsc.first_word(r)] += 1
    print(name, "first proof word by seed:", {seed: dict(words.most_common()) for seed, words in sorted(by_seed.items())})
    print(name, "accepted:", sum(r["verdict"]["status"] == "accepted" for r in rows), "| proof caps:", sum(r["proof_cap_hit"] for r in rows),
          "| first line column:", dict(C(len(r["body"]) - len(r["body"].lstrip(" ")) for r in rows)))
    seconds = [r["generation_seconds"] for r in rows]
    print(name, f"generation seconds: mean {statistics.mean(seconds):.1f} max {max(seconds):.1f} sum {sum(seconds):.1f}")
a = sum(fsc.first_word(r) == "rw" and r["seed"] == 7013 for r in arm); b = sum(r["seed"] == 7013 for r in arm) - a
c = sum(fsc.first_word(r) == "rw" and r["seed"] == 7027 for r in arm); d = sum(r["seed"] == 7027 for r in arm) - c
print("rw table (seed 7013 yes, no; seed 7027 yes, no):", a, b, c, d, "| Fisher two-sided p:", f"{fsc.fisher_two_sided(a, b, c, d):.3g}")
cross = C((thought_text(r, ouro_tok, 4) == GENERIC, fsc.first_word(r)) for r in arm)
print("arm (thought is the most frequent SFT thought, first proof word):", dict(cross))
print("arm thought is the most frequent SFT thought, by seed:", dict(C((r["seed"], thought_text(r, ouro_tok, 4) == GENERIC) for r in arm)))
print("arm proofs that start with have:", sum(fsc.first_word(r) == "have" for r in arm), "| screen:", sum(fsc.first_word(r) == "have" for r in screen))
cap_time = [r["generation_seconds"] for r in arm if r["proof_cap_hit"]]
print(f"arm attempts at the proof cap: {len(cap_time)} | mean seconds {statistics.mean(cap_time):.1f} | max {max(cap_time):.1f}")

print("== proof caps and repeated lines")
SETS = (("qwen in_sample_greedy", ["controls/qwen-in_sample_greedy/attempts.jsonl"]),
        ("qwen fresh_sampled_separate", ["controls/qwen-fresh_sampled_separate/attempts.jsonl"]),
        ("qwen screen stage A", ["screen/qwen/divisibility/stage-a.jsonl", "screen/qwen/gcd/stage-a.jsonl", "screen/qwen/congruences/stage-a.jsonl"]),
        ("ouro fresh_gcd_sft_fence", ["controls/ouro-fresh_gcd_sft_fence/attempts.jsonl"]),
        ("ouro screen GCD", ["final/ouro-gcd/stage-a.jsonl"]))
for name, paths in SETS:
    rows = load(*paths)
    cap = [r for r in rows if r["proof_cap_hit"]]
    rest = [r for r in rows if not r["proof_cap_hit"]]
    print(f"{name}: rows {len(rows)} | at the proof cap {len(cap)}, low distinct share {sum(low_distinct(r)[0] for r in cap)}"
          f" | below the cap {len(rest)}, low distinct share {sum(low_distinct(r)[0] for r in rest)}"
          f" | cap rows with one proof line {sum(low_distinct(r)[1] == 1 for r in cap)}")

print("== Qwen arm fresh_sampled_separate")
q = load("controls/qwen-fresh_sampled_separate/attempts.jsonl")
qs = load("screen/qwen/divisibility/stage-a.jsonl", "screen/qwen/gcd/stage-a.jsonl", "screen/qwen/congruences/stage-a.jsonl")
print("rows", len(q), "| groups", len({r["group"] for r in q}), "| same groups as the screen:", {r["group"] for r in q} == {r["group"] for r in qs})
print("by cell (attempts, accepted):", {f"{c}/{b}": (n, sum(r["verdict"]["status"] == "accepted" for r in q if (r["concept"], r["band"]) == (c, b)))
                                         for (c, b), n in sorted(C((r["concept"], r["band"]) for r in q).items())})
seconds = [r["generation_seconds"] for r in q]
print(f"generation seconds: mean {statistics.mean(seconds):.1f} max {max(seconds):.1f}")
qwen_tok = Tokenizer.from_file(str(B / "tok/qwen/tokenizer.json"))
print("thought is the most frequent SFT thought:", sum(thought_text(r, qwen_tok, 248069) == GENERIC for r in q), "of", len(q),
      "| by seed:", dict(C(r["seed"] for r in q if thought_text(r, qwen_tok, 248069) == GENERIC)))
print("screen rows, the same count:", sum(thought_text(r, qwen_tok, 248069) == GENERIC for r in qs), "of", len(qs),
      "| by seed:", dict(C(r["seed"] for r in qs if thought_text(r, qwen_tok, 248069) == GENERIC)))
g = load("controls/qwen-in_sample_greedy/attempts.jsonl")
gsec = [r["generation_seconds"] for r in g]
print(f"in_sample_greedy generation seconds: mean {statistics.mean(gsec):.1f} max {max(gsec):.1f} | rows {len(g)}")
