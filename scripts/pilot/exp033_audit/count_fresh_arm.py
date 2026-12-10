"""Count one fresh control arm from its saved rows and compare with its summary. No model runs. Laptop count."""
import collections
import hashlib
import json
import sys

arm_dir = sys.argv[1]
raw = open(f"{arm_dir}/attempts.jsonl", "rb").read()
summary = json.load(open(f"{arm_dir}/summary.json"))
rows = [json.loads(line) for line in raw.decode().splitlines()]
C = collections.Counter

print("sha256 of the rows equals the summary:", hashlib.sha256(raw).hexdigest() == summary["attempts_sha256"])
print("attempts:", len(rows), "| groups:", len({r["group"] for r in rows}), "| ids:", len({r["id"] for r in rows}),
      "| summary:", summary["attempts"], summary["groups"])
print("attempts for each group:", dict(C(C(r["group"] for r in rows).values())))
print("keys of a row:", sorted(rows[0]))
print("keys of a verdict:", sorted(rows[0]["verdict"]))
print("verdicts:", dict(C(r["verdict"]["status"] for r in rows)), "| summary:", summary["verdicts"])
print("proof caps:", sum(bool(r["proof_cap_hit"]) for r in rows), "| summary:", summary["proof_caps"])
print("sampled tokens:", sum(len(r["sampled_positions"]) for r in rows), "| summary:", summary["sampled_tokens"])
print("generation seconds:", round(sum(r["generation_seconds"] for r in rows), 1), "| summary:", round(summary["generation_seconds"], 1))
print("Lean calls:", sum(r["verdict"]["lean_calls"] for r in rows), "| summary:", summary["lean_calls"])
print("stage, role:", dict(C((r.get("stage"), r.get("role")) for r in rows)))
print("concept x band:", dict(sorted(C((r.get("concept"), r.get("band")) for r in rows).items())))
print("widest support:", dict(C(r.get("widest_support") for r in rows)))
print("seed equals sampling seed:", dict(C(r["seed"] == r.get("sampling_seed") for r in rows)), "| distinct sampling seeds:",
      len({r.get("sampling_seed") for r in rows}), "| distinct seeds:", len({r["seed"] for r in rows}))
print("forced prefix token ids:", dict(C(tuple(r["generation"]["prefix_token_ids"]) for r in rows)))
print("forced closure positions (count for each row):", dict(C(len(r["forced_closure_positions"]) for r in rows)))
ts = sorted(r["thought_sampled"] for r in rows)
print("thought tokens: min", ts[0], "median", ts[len(ts) // 2], "max", ts[-1], "| at 4096:", sum(t >= 4096 for t in ts),
      "| summary thought caps:", summary["thought_caps"])
ps = sorted(len(r["generation"]["suffix_token_ids"]) for r in rows)
print("proof tokens: min", ps[0], "median", ps[len(ps) // 2], "max", ps[-1], "| at 4096:", sum(p >= 4096 for p in ps))

# Body: first line column and first word.
def first_line(body):
    for line in body.split("\n"):
        if line.strip():
            return line
    return ""
cols, words = C(), C()
for r in rows:
    line = first_line(r["body"])
    cols[len(line) - len(line.lstrip(" "))] += 1
    words[line.split()[0] if line.split() else "<empty>"] += 1
print("first proof line column:", dict(sorted(cols.items())))
print("first word of the body (top 12):", words.most_common(12))
print("empty bodies:", sum(not r["body"].strip() for r in rows))

# Verdict fields of the rejected rows.
ended = [r for r in rows if not r["proof_cap_hit"]]
print("rows that end before the proof cap:", len(ended), dict(C(r["verdict"]["status"] for r in ended)))
for key in sorted({k for r in rows for k in r["verdict"]} - {"status", "lean_calls"}):
    values = C(json.dumps(r["verdict"].get(key), sort_keys=True)[:70] for r in rows)
    print(f"verdict[{key}]: {len(values)} distinct; top:", values.most_common(4))
lines = C()
for r in ended:
    n = r["verdict"].get("first_error_body_line")
    lines["line 1" if n == 1 else "lines 2 to 3" if n in (2, 3) else "line 4 or later" if n else "no line"] += 1
print("first error line of the rows that end before the cap:", dict(lines))
caps = [r for r in rows if r["proof_cap_hit"]]
lines = C()
for r in caps:
    n = r["verdict"].get("first_error_body_line")
    lines["line 1" if n == 1 else "lines 2 to 3" if n in (2, 3) else "line 4 or later" if n else "no line"] += 1
print("first error line of the rows at the cap:", dict(lines))
groups = collections.defaultdict(list)
for r in rows:
    groups[r["group"]].append(r["verdict"]["status"])
print("groups with an accepted attempt:", sum("accepted" in v for v in groups.values()), "of", len(groups))
