"""Simulate the sampler alone: one seed for all theorems against one seed for each theorem.

Usage: python3 seed_coupling_simulation.py

The script loads no model and reads no project file. It makes 216 probability vectors over 50 tokens. Token 0 holds
about 0.74 of each vector and token 1 holds about 0.04. For each of 200 seeds it draws one token for each vector
with torch.multinomial, the function that generation uses. With a shared seed it sets the seed before each vector,
as sample_segment() in student_policy_rl.py does before each theorem. With separate seeds each (seed, vector) pair
gets its own seed. It prints, for each rule, the number of seeds in which token 1 takes half of the vectors or more.

The CPU generator of the laptop differs from the CUDA generator of the cluster. The simulation shows the effect of
the seeding rule. It does not reproduce the random numbers of a cluster run.

Peak memory: 216 x 50 floats, below 1 MB. Run time: about 5 s on one CPU core.
"""

from collections import Counter

import torch

VECTORS, TOKENS, SEEDS = 216, 50, range(7000, 7200)


def vectors():
    make = torch.Generator().manual_seed(0)
    base = torch.rand(VECTORS, TOKENS, generator=make) * 0.01
    base[:, 0] = 0.75 + 0.1 * torch.rand(VECTORS, generator=make)
    base[:, 1] = 0.02 + 0.04 * torch.rand(VECTORS, generator=make)
    return base / base.sum(1, keepdim=True)


def draws(probs, seed, separate):
    picks = []
    for index, row in enumerate(probs):
        torch.manual_seed(seed * 100003 + index if separate else seed)
        picks.append(torch.multinomial(row.unsqueeze(0), 1).item())
    return Counter(picks)


def main():
    probs = vectors()
    print(f"mean probability of token 0: {probs[:, 0].mean().item():.3f}; of token 1: {probs[:, 1].mean().item():.3f}")
    for separate in (False, True):
        counts = [draws(probs, seed, separate) for seed in SEEDS]
        share = [count[1] / VECTORS for count in counts]
        print(f"{'separate seeds' if separate else 'shared seed'}, {len(share)} seeds:"
              f" token 1 takes no vector in {sum(value == 0 for value in share)} seeds"
              f" and half of the vectors or more in {sum(value >= 0.5 for value in share)} seeds;"
              f" one token takes all {VECTORS} vectors in {sum(max(count.values()) == VECTORS for count in counts)} seeds;"
              f" mean share of token 1 {sum(share) / len(share):.4f}, largest share {max(share):.3f}")


if __name__ == "__main__":
    main()
