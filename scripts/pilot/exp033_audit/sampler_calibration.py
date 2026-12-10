"""Do the sampled tokens follow the distribution that the pilot sampler records? Saved episode records only, no model.

Each saved step keeps the token ids and logits that the pilot sampler passes on (after temperature, top-k and top-p).
If the generation library applies no later change, a sampled token follows softmax(logits). A later temperature t
gives softmax(logits / t). The script estimates t by maximum likelihood and tests t = 1.
Known answers: tokens drawn from the recorded steps with t = 1 (must return t near 1) and with t = 0.6 and 0.8
(must reject t = 1). Memory: at most 7,412 steps of at most 50 floats.
"""
import json, math, random, sys

base = sys.argv[1]
GRID = [0.30 + 0.01 * k for k in range(171)]  # 0.30 to 2.00


def probs(logits, t=1.0):
    top = max(logits)
    weights = [math.exp((value - top) / t) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def log_likelihood(steps, picks, t):
    return sum(math.log(probs(logits, t)[pick]) for (_, logits), pick in zip(steps, picks))


def estimate(steps, picks):
    values = [log_likelihood(steps, picks, t) for t in GRID]
    best = max(range(len(GRID)), key=values.__getitem__)
    inside = [GRID[k] for k in range(len(GRID)) if values[best] - values[k] <= 1.92]  # 95% likelihood interval
    at_one = values[GRID.index(min(GRID, key=lambda t: abs(t - 1.0)))]
    return GRID[best], min(inside), max(inside), 2 * (values[best] - at_one)


def top_one(steps, picks):
    expected = sum(max(probs(logits)) for _, logits in steps)
    variance = sum(max(probs(logits)) * (1 - max(probs(logits))) for _, logits in steps)
    seen = sum(logits[pick] == max(logits) for (_, logits), pick in zip(steps, picks))
    return seen, expected, (seen - expected) / math.sqrt(variance)


def outside_nucleus(steps, picks, p):
    """Steps whose sampled token a later top-p filter with this p would remove (the lowest tokens with mass <= 1 - p)."""
    count = 0
    for (_, logits), pick in zip(steps, picks):
        q = probs(logits)
        order = sorted(range(len(q)), key=q.__getitem__)
        mass = 0.0
        for index in order:
            mass += q[index]
            if index == pick:
                count += mass <= 1 - p and len(q) > 1
                break
    return count


for model in ("qwen", "ouro"):
    rows = [json.loads(line) for line in open(f"{base}/{model}/episodes.jsonl")]
    config = json.load(open(f"{base}/{model}/run-config.json"))["config"]
    steps, picks, single = [], [], 0
    for row in rows:
        tokens = [row["sequence"][position] for position in row["sampled_positions"]]
        if len(tokens) != len(row["supports"]):
            raise SystemExit("steps and sampled tokens differ")
        for token, record in zip(tokens, row["supports"], strict=True):
            if token not in record["ids"]:
                raise SystemExit("a sampled token is outside its recorded support")
            if len(record["ids"]) == 1:
                single += 1
                continue
            steps.append((record["ids"], record["logits"]))
            picks.append(record["ids"].index(token))
    print(f"== {model}: rows {len(rows)} | sampling settings of the run: temperature {config.get('temperature')}, top-k {config.get('top_k')},"
          f" top-p {config.get('top_p')} | steps {single + len(steps)} | steps with one token {single} | steps with a choice {len(steps)}")
    t, low, high, ratio = estimate(steps, picks)
    seen, expected, z = top_one(steps, picks)
    print(f"   later temperature, maximum likelihood: {t:.2f} | 95% likelihood interval {low:.2f} to {high:.2f} | likelihood-ratio statistic against 1.0: {ratio:.2f}")
    print(f"   sampled token is the most probable token: {seen} of {len(steps)} | expected {expected:.1f} | z = {z:+.2f}")
    print("   sampled tokens that a later top-p filter would remove:", {p: outside_nucleus(steps, picks, p) for p in (0.8, 0.9, 0.95)},
          "| largest rank of a sampled token:", max(sorted(logits, reverse=True).index(logits[pick]) + 1 for (_, logits), pick in zip(steps, picks)))
    rng = random.Random(20261209)
    for true_t in (1.0, 0.8, 0.6):
        estimates, rejected = [], 0
        for _ in range(200):
            drawn = [rng.choices(range(len(logits)), weights=probs(logits, true_t))[0] for _, logits in steps]
            t_hat, lo, hi, _ = estimate(steps, drawn)
            estimates.append(t_hat)
            rejected += not (lo <= 1.0 <= hi)
        estimates.sort()
        print(f"   known answer, 200 simulated sets drawn with temperature {true_t}: median estimate {estimates[100]:.2f}"
              f" | 5% to 95%: {estimates[10]:.2f} to {estimates[190]:.2f} | sets that reject 1.0: {rejected} of 200")
