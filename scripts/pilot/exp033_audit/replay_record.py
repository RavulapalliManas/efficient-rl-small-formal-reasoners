"""Difference between cached generation and a pass without cache in a saved policy-update record. No model runs.

Run: python3 -I replay_record.py <folder with updates.jsonl and episodes.jsonl of one run>
Each report of updates.jsonl holds one row for each episode of its theorem group, in the order of episodes.jsonl.
"""
import hashlib, json, sys

folder = sys.argv[1]
raw = open(f"{folder}/updates.jsonl", "rb").read()
reports = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
episodes = [json.loads(line) for line in open(f"{folder}/episodes.jsonl")]
rows = [row for report in reports for row in report["samples"]]
if len(rows) != len(episodes):
    raise SystemExit("the update rows and the episodes differ in count")
print("updates.jsonl sha256", hashlib.sha256(raw).hexdigest(), "| reports", len(reports), "| states", [report["state"] for report in reports])
compared = [(len(episode["sampled_positions"]), len(episode["sequence"]), row["behavior_replay_logprob_difference"])
            for episode, row in zip(episodes, rows, strict=True) if "behavior_replay_logprob_difference" in row]
print("episodes", len(episodes), "| episodes with a comparison", len(compared))
for sampled, length, difference in sorted(compared):
    print(f"   sampled tokens {sampled} | sequence {length} | mean {difference['mean']:.4f} | max {difference['max']:.4f}")
if compared:
    print("sampled tokens in the compared episodes:", sum(item[0] for item in compared), "| longest sequence:", max(item[1] for item in compared),
          f"| mean of an episode: {min(item[2]['mean'] for item in compared):.4f} to {max(item[2]['mean'] for item in compared):.4f}",
          f"| largest difference: {max(item[2]['max'] for item in compared):.4f}")

# A step whose recorded token set holds one token gives a difference of 0 by construction. Count the steps with a choice.
print("steps with more than one token in the recorded set, for each compared episode:")
total_choice = 0
for episode, row in zip(episodes, rows, strict=True):
    if "behavior_replay_logprob_difference" not in row:
        continue
    choice = [index for index, step in enumerate(episode["supports"]) if len(step["ids"]) > 1]
    total_choice += len(choice)
    n = len(episode["supports"])
    mean = row["behavior_replay_logprob_difference"]["mean"]
    late = sum(index >= 100 for index in choice)
    print(f"   sampled tokens {n} | steps with a choice {len(choice)} | of them after the first 100 sampled tokens {late}"
          f" | last such step at sampled token {choice[-1] + 1 if choice else None} | mean difference for a step with a choice {mean * n / len(choice) if choice else float('nan'):.4f}")
print("steps with a choice in the compared episodes:", total_choice)
