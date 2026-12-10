"""Draw the data figures of docs/tex/project_report.tex from recorded counts.

Every count below is copied from a recount record, named in the comment above it.
No model, Lean call, or remote file is read. Peak memory is a few MB.

Run from the repository root:
    uv run --with matplotlib python scripts/report/make_report_figures.py
Outputs: docs/tex/figures/*.pdf (vector, editable text).
Class figures by MDP version (PDF and PNG, docs/tex/figures/fig_mdp_*), and nothing else:
    uv run --with matplotlib python scripts/report/make_report_figures.py --mdp
"""

from math import sqrt
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "docs" / "tex" / "figures"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})

# One neutral family for baselines, one signal colour for RL, one accent for drops.
PARENT = "#7884B4"
RL = "#0F4D92"
DROP = "#B64342"
GREY = "#A8A8A8"
LIGHT = "#D8D8D8"
MM = 1 / 25.4  # inches per millimetre; the report text width is 165 mm


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n trials, as (centre, low, high)."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def label(ax, s):
    ax.text(-0.18, 1.06, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def save(fig, name, png=False):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    if png:
        fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fig_pmix():
    """Probability that a group of G attempts is mixed, Equation pmix of the report."""
    fig, ax = plt.subplots(figsize=(88 * MM, 58 * MM))
    ps = [i / 1000 for i in range(1001)]
    for g, colour in ((4, PARENT), (8, RL)):
        ax.plot(ps, [1 - p**g - (1 - p) ** g for p in ps], color=colour, lw=1.4)
        ax.text(0.5, 1 - 2 * 0.5**g + 0.03, f"G = {g}", color=colour, ha="center", va="bottom")
    ax.axvspan(0, 0.05, color=LIGHT, lw=0)
    ax.text(0.09, 0.03, "p < 0.05: most groups\ngive no gradient", fontsize=7, color="#606060")
    for g in (4, 8):
        y = 1 - 0.05**g - 0.95**g
        ax.plot([0.05], [y], "o", ms=3.5, color=RL if g == 8 else PARENT)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Acceptance rate p per attempt")
    ax.set_ylabel("P(group is mixed)")
    save(fig, "pmix")


def fig_rlp():
    """Experiment 9. Source: archived report (commit e3b7747), Experiment 9 result and Table primitive."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(150 * MM, 55 * MM), gridspec_kw={"wspace": 0.55})
    # Mean reasoned log probability of the hidden target at 14 fixed positions.
    a.plot([0, 1], [-3.891959, -2.059282], "-o", color=RL, ms=4, lw=1.4)
    a.set_xticks([0, 1], ["Start", "End"])
    a.set_xlim(-0.3, 1.3)
    a.set_ylabel("Mean log p(target | reasoning)")
    a.set_title("Training reward signal rose", loc="left")
    label(a, "a")
    # Held-out answers, n = 108 questions.
    rows = (("Correct answer", 42, 21, RL), ("No readable answer", 17, 69, DROP))
    for name, k0, k1, colour in rows:
        c0, l0, h0 = wilson(k0, 108)
        c1, l1, h1 = wilson(k1, 108)
        b.errorbar([0, 1], [c0, c1], yerr=[[c0 - l0, c1 - l1], [h0 - c0, h1 - c1]],
                   fmt="-o", color=colour, ms=4, lw=1.4, capsize=2, elinewidth=0.8)
        b.text(1.08, c1, f"{name}\n{k0}/108 → {k1}/108", color=colour, va="center", fontsize=7)
    b.set_xticks([0, 1], ["Start", "End"])
    b.set_xlim(-0.3, 1.0)
    b.set_ylim(0, 0.8)
    b.set_ylabel("Fraction of held-out answers")
    b.set_title("Held-out accuracy fell", loc="left")
    label(b, "b")
    save(fig, "rlp_divergence")


def fig_interleaved():
    """Experiment 20. Source: docs/EXPERIMENTS.md, 'EXP-020 validation recount, 11 October 2026'."""
    rows = [
        ("One fixed tactic (no model)", 0, GREY),
        ("SFT v2 (start)", 0, PARENT),
        ("Common SFT", 13, PARENT),
        ("SFT/GRPO branch", 6, DROP),
        ("SFT/RLP branch", 15, "#B4C0E4"),
    ]
    fig, ax = plt.subplots(figsize=(110 * MM, 50 * MM))
    for i, (name, k, colour) in enumerate(rows):
        c, lo, hi = wilson(k, 392)
        ax.barh(i, 100 * c, color=colour, height=0.6)
        ax.errorbar(100 * c, i, xerr=[[100 * (c - lo)], [100 * (hi - c)]], color="#272727",
                    capsize=2, elinewidth=0.8, lw=0)
        ax.text(100 * hi + 0.25, i, f"{k}/392", va="center", fontsize=7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 8)
    ax.set_xlabel("Non-trivial validation statements proved (%), 8 attempts each")
    save(fig, "interleaved")


def fig_mixed():
    """Experiment 19 fixed-mixture run. Source: docs/EXPERIMENTS.md, 'Fixed-mixture midterm completion'."""
    rows = [
        ("DEV, seed 1", 9, 13, 24),
        ("DEV, seed 2", 9, 13, 24),
        ("Original theorems,\nfrom scratch", 9, 15, 128),
        ("Practice starts,\npart of proof given", 8, 16, 48),
    ]
    fig, ax = plt.subplots(figsize=(120 * MM, 58 * MM))
    for i, (name, k0, k1, n) in enumerate(rows):
        c0, l0, h0 = wilson(k0, n)
        c1, l1, h1 = wilson(k1, n)
        ax.plot([c0, c1], [i, i], color=LIGHT, lw=3, zorder=1)
        ax.errorbar(c0, i + 0.12, xerr=[[c0 - l0], [h0 - c0]], fmt="o", color=PARENT, ms=4,
                    capsize=2, elinewidth=0.8, zorder=2)
        ax.errorbar(c1, i - 0.12, xerr=[[c1 - l1], [h1 - c1]], fmt="o", color=RL, ms=4,
                    capsize=2, elinewidth=0.8, zorder=3)
        ax.text(0.98, i, f"{k0}/{n} → {k1}/{n}", va="center", ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fraction of attempts accepted by Lean")
    ax.plot([], [], "o", color=PARENT, label="SFT parent")
    ax.plot([], [], "o", color=RL, label="After RL")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    save(fig, "mixed_gain")


def fig_curriculum():
    """Experiment 23. Source: README.md EXP-023 row; archived report appendix 'Current Lean loop', first-action table."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(160 * MM, 52 * MM),
                               gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.7})
    # First action on the same 784 validation attempts.
    outcomes = {"SFT parent": (739, 40, 5), "Ordered RL": (696, 88, 0)}
    parts = (("Stops at once", LIGHT), ("Valid action", PARENT), ("Complete proof", RL))
    for i, (name, counts) in enumerate(outcomes.items()):
        left = 0
        for (part, colour), k in zip(parts, counts):
            a.barh(i, k, left=left, color=colour, height=0.55, label=part if i == 0 else None)
            left += k
        a.text(786, i, f" valid {counts[1]}, proofs {counts[2]}", va="center", fontsize=7)
    a.set_yticks([0, 1], list(outcomes))
    a.invert_yaxis()
    a.set_xlim(0, 784)
    a.set_xlabel("First action, 784 validation attempts")
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3)
    label(a, "a")
    # Easy retention, n = 48 attempts per model.
    models = (("SFT parent", 24, PARENT), ("Ordered RL", 20, DROP), ("Shuffled RL", 21, DROP))
    for i, (name, k, colour) in enumerate(models):
        c, lo, hi = wilson(k, 48)
        b.errorbar(i, c, yerr=[[c - lo], [hi - c]], fmt="o", color=colour, ms=4.5, capsize=2.5,
                   elinewidth=0.8)
        b.text(i + 0.12, c, f"{k}/48", va="center", fontsize=7)
    b.set_xticks(range(3), [m[0] for m in models], rotation=20, ha="right", rotation_mode="anchor")
    b.set_xlim(-0.5, 2.7)
    b.set_ylim(0, 1)
    b.set_ylabel("Easy retention, fraction accepted")
    label(b, "b")
    save(fig, "curriculum_outcome")


def fig_probe():
    """Stage probe, v1 prompt. Sources: docs/EXPERIMENTS.md, 'Probe result, v1 prompt, 13 October 2026'
    (per-family counts, original labels) and 'Corrections from the numbers audit' (final stage labels)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(160 * MM, 55 * MM),
                               gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.55})
    # Tasks per final stage: mixed, all fail, all succeed.
    stages = {"S0": (44, 11, 1, 56), "S1": (14, 18, 0, 32), "S2": (8, 24, 0, 32)}
    for name, (*counts, n) in stages.items():
        assert sum(counts) == n, name
    parts = (("Mixed (gradient)", RL), ("All fail", LIGHT), ("All accepted", PARENT))
    for i, (name, (*counts, n)) in enumerate(stages.items()):
        bottom = 0
        for (part, colour), k in zip(parts, counts):
            a.bar(i, k, bottom=bottom, color=colour, width=0.6, label=part if i == 0 else None)
            bottom += k
        a.text(i, counts[0] / 2, str(counts[0]), ha="center", va="center", color="white", fontsize=7)
        a.text(i, n + 1, f"n = {n}", ha="center", va="bottom", fontsize=7)
    a.set_xticks(range(3), list(stages))
    a.set_ylim(0, 62)
    a.set_ylabel("Theorems")
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2)
    label(a, "a")
    # Accepted attempts per S2 family, n = 64 each.
    families = (("coprime", 0), ("modcomp", 1), ("parityshift", 1), ("dvdlin", 8), ("modrefine", 32))
    assert sum(k for _, k in families) == 42
    for i, (name, k) in enumerate(families):
        b.barh(i, k, color=GREY if name == "modrefine" else RL, height=0.6)
        b.text(k + 0.8, i, f"{k}/64", va="center", fontsize=7)
    b.set_yticks(range(len(families)), [f[0] for f in families])
    b.set_xlim(0, 64)
    b.set_xlabel("Accepted attempts (of 64), original S2 families")
    label(b, "b")
    save(fig, "stage_probe")


def fig_oct19_heldout():
    """EXP-028 selection set: project arms within 2 attempts, and the Kimina capability probe."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(165 * MM, 62 * MM),
                               gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.6})
    # (a) Selection theorems solved within 2 attempts, as (name, solved, theorems assessed, colour).
    rows = [
        # docs/EXPERIMENTS.md, "E0 result, 18 October 2026 IST"
        ("S (E0)", 1, 163, PARENT),
        # docs/EXPERIMENTS.md, "E2 result and lemma data, 18 October 2026 IST"
        ("S + step search (E2)", 1, 163, PARENT),
        # docs/EXPERIMENTS.md, "R result and E3 result, 19 October 2026 IST"
        ("Lemma-section SFT from B (E3)", 1, 164, PARENT),
        # docs/EXPERIMENTS.md, "E5 result and the E3 comparison, 19 October 2026 IST"
        ("SFT seed 2 from B (E5)", 0, 164, PARENT),
        # docs/EXPERIMENTS.md, "E7 result: R on the selection set, 19 October 2026 IST"
        ("R (E7)", 1, 164, RL),
        # docs/EXPERIMENTS.md, "E6 result: filtered RL on the selection set, 19 October 2026 IST"
        ("RL_filtered (E6)", 2, 164, RL),
    ]
    # Kimina-Prover-Distill-0.6B, unbiased pass@2 (%) from 8 samples on each of 164 theorems; not a k/n count.
    kimina = [
        # docs/EXPERIMENTS.md, "Kimina capability probe result, 19 October 2026 IST" (Lease 3, 11.35%)
        ("Kimina, draw 1", 11.345818815331011),
        # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST";
        # recount in .private/ops/report_recount_20261019_v1/ (Lease 4)
        ("Kimina, draw 2", 11.67247386759582),
    ]
    for i, (name, k, n, colour) in enumerate(rows):
        c, lo, hi = wilson(k, n)
        a.barh(i, 100 * c, color=colour, height=0.6)
        a.errorbar(100 * c, i, xerr=[[100 * (c - lo)], [100 * (hi - c)]], color="#272727",
                   capsize=2, elinewidth=0.8, lw=0)
        a.text(100 * hi + 0.3, i, f"{k}/{n}", va="center", fontsize=7)
    for i, (name, v) in enumerate(kimina, start=len(rows)):
        a.barh(i, v, color=GREY, height=0.6)
        a.text(v + 0.3, i, f"{v:.2f}%", va="center", fontsize=7)
    a.axhline(len(rows) - 0.5, color=LIGHT, lw=0.8)
    a.set_yticks(range(len(rows) + len(kimina)), [r[0] for r in rows + kimina])
    a.invert_yaxis()
    a.set_xlim(0, 15)
    a.set_xticks([0, 5, 10, 15])
    a.set_xlabel("Theorems proved within 2 attempts (%)")
    label(a, "a")
    # (b) Kimina theorems solved within 8 samples, by reference-proof length, as (theorems, solved).
    bins = ("≤20 lines", "21–40", ">40")
    # docs/EXPERIMENTS.md, "Kimina capability probe result, 19 October 2026 IST", length rows of the table
    draw1 = ((62, 28), (42, 13), (60, 6))
    # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST";
    # recount in .private/ops/report_recount_20261019_v1/ (Lease 4 length bins)
    draw2 = ((62, 20), (42, 12), (60, 8))
    assert [n for n, _ in draw1] == [n for n, _ in draw2] and sum(n for n, _ in draw1) == 164
    # Solved totals: 47 of 164 ("Kimina capability probe result") and 40 of 164 ("Kimina second draw (Lease 4)").
    assert sum(k for _, k in draw1) == 47 and sum(k for _, k in draw2) == 40
    for draw, colour, dx, name in ((draw1, GREY, -0.2, "Draw 1"), (draw2, "#606060", 0.2, "Draw 2")):
        for i, (n, k) in enumerate(draw):
            c, lo, hi = wilson(k, n)
            b.bar(i + dx, 100 * c, color=colour, width=0.38, label=name if i == 0 else None)
            b.errorbar(i + dx, 100 * c, yerr=[[100 * (c - lo)], [100 * (hi - c)]], color="#272727",
                       capsize=2, elinewidth=0.8, lw=0)
            b.text(i + dx, 100 * hi + 1.5, str(k), ha="center", va="bottom", fontsize=7)
    b.set_xticks(range(3), [f"{s}\nn = {n}" for s, (n, _) in zip(bins, draw1)])
    b.set_ylim(0, 70)
    b.set_xlabel("Reference proof length")
    b.set_ylabel("Proved within 8 attempts (%)")
    b.legend(loc="upper right")
    label(b, "b")
    save(fig, "oct19_heldout")


def fig_oct19_rl_filtered():
    """RL_filtered on its 62 TRAIN tasks: acceptance by training quarter and per-task first and last visit."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(165 * MM, 60 * MM),
                               gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.4})
    # (a) Accepted attempts per training quarter, of 1,012 attempts each.
    # docs/EXPERIMENTS.md, "RL_filtered result: learning on the 62 filtered TRAIN tasks, 19 October 2026 IST"
    quarters = (404, 500, 576, 602)
    # Same section: 2,082 of 4,048 attempts.
    assert sum(quarters) == 2082 and 4 * 1012 == 4048
    for i, k in enumerate(quarters):
        c, lo, hi = wilson(k, 1012)
        a.bar(i, 100 * c, color=RL, width=0.6)
        a.errorbar(i, 100 * c, yerr=[[100 * (c - lo)], [100 * (hi - c)]], color="#272727",
                   capsize=2, elinewidth=0.8, lw=0)
        a.text(i, 100 * hi + 1.5, str(k), ha="center", va="bottom", fontsize=7)
    # S before RL on the same 62 tasks: tasks by accepted attempts of 4 in pass_rates, {accepted: tasks}.
    # docs/EXPERIMENTS.md, "Rollout speed result and pass-rate map, 19 October 2026 IST"
    s_tasks = {1: 48, 2: 10, 3: 4}
    s_acc, s_att = sum(k * t for k, t in s_tasks.items()), 4 * sum(s_tasks.values())
    # 80 of 248 attempts; "RL_filtered result" states the mean as 0.323.
    assert (s_acc, s_att) == (80, 248) and round(s_acc / s_att, 3) == 0.323
    a.axhline(100 * s_acc / s_att, color=PARENT, ls="--", lw=1.0, zorder=3)
    a.text(3.4, 100 * s_acc / s_att + 1, f"S before RL\n{s_acc}/{s_att}", color=PARENT, va="bottom", fontsize=7)
    a.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
    a.set_xlim(-0.5, 4.4)
    a.set_ylim(0, 72)
    a.set_xlabel("Training quarter (1,012 attempts each)")
    a.set_ylabel("Accepted attempts (%)")
    label(a, "a")
    # (b) Tasks by accepted attempts of 4 at the first visit (row index) and the last visit (column index).
    # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST";
    # recount in .private/ops/report_recount_20261019_v1/ (per-task first and last visit table)
    visits = (
        (17, 0, 0, 1, 7),
        (3, 0, 0, 5, 7),
        (2, 0, 0, 0, 8),
        (1, 0, 0, 1, 5),
        (0, 0, 0, 1, 4),
    )
    assert sum(map(sum, visits)) == 62
    cells = [(f, s, visits[f][s]) for f in range(5) for s in range(5)]
    higher = sum(k for f, s, k in cells if s > f)
    lower = sum(k for f, s, k in cells if s < f)
    equal = sum(k for f, s, k in cells if s == f)
    # "RL_filtered result": 33 tasks improve and 7 worsen; the recount gives 22 unchanged.
    assert (higher, lower, equal) == (33, 7, 22)
    # "RL_filtered result": first-visit mean 0.306 and last-visit mean 0.597, over 62 tasks x 4 attempts.
    assert round(sum(f * k for f, s, k in cells) / 248, 3) == 0.306
    assert round(sum(s * k for f, s, k in cells) / 248, 3) == 0.597
    b.plot([-0.5, 4.5], [-0.5, 4.5], ls="--", color=GREY, lw=0.8, zorder=1)
    for f, s, k in cells:
        if k == 0:
            continue
        colour = RL if s > f else DROP if s < f else GREY
        b.scatter(f, s, s=36 * k, color=colour, lw=0, zorder=2)
        if k >= 3:
            b.text(f, s, str(k), ha="center", va="center", fontsize=6.5, zorder=3,
                   color="#272727" if colour == GREY else "white")
    for y, text, colour in ((2.0, f"{higher} higher", RL), (1.5, f"{lower} lower", DROP),
                            (1.0, f"{equal} equal", "#606060")):
        b.text(2.5, y, text, color=colour, va="center", fontsize=7)
    b.set_xticks(range(5))
    b.set_yticks(range(5))
    b.set_xlim(-0.6, 4.6)
    b.set_ylim(-0.6, 4.6)
    b.set_aspect("equal")
    b.set_xlabel("First visit (accepted of 4)")
    b.set_ylabel("Last visit (accepted of 4)")
    label(b, "b")
    save(fig, "oct19_rl_filtered")


def fig_oct19_curriculum():
    """C against S and R on TRAIN tasks: first-visit acceptance, format errors and action length by quarter."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(165 * MM, 55 * MM), gridspec_kw={"wspace": 0.55})
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    # (a) Accepted attempts by quarter of C's first-pass task order (126, 126, 126 and 128 tasks, 4 attempts each).
    # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST";
    # recount in .private/ops/report_recount_20261019_v1/ (quarter denominators)
    den = (504, 504, 504, 512)
    # docs/EXPERIMENTS.md, "C result: curriculum order raises TRAIN acceptance and narrows the policy, 19 October 2026 IST"
    s_q = (42, 27, 12, 3)
    c_q = (56, 35, 33, 6)
    # Same section: S accepts 84 of 2,024 and C's first pass 130 of 2,024.
    assert sum(den) == 2024 and sum(s_q) == 84 and sum(c_q) == 130
    for counts, colour, dx, name in ((s_q, PARENT, -0.2, "S"), (c_q, RL, 0.2, "C")):
        for i, (k, n) in enumerate(zip(counts, den)):
            p, lo, hi = wilson(k, n)
            a.bar(i + dx, 100 * p, color=colour, width=0.38, label=name if i == 0 else None)
            a.errorbar(i + dx, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="#272727",
                       capsize=2, elinewidth=0.8, lw=0)
    a.set_xticks(range(4), quarters)
    a.set_ylim(0, 16)
    a.set_xlabel("Quarter of C's first-epoch order")
    a.set_ylabel("Accepted attempts (%)")
    a.legend(loc="upper right")
    label(a, "a")
    # (b) Format errors by quarter of training actions: rows in group order, 4 blocks of q = n // 4 rows.
    # C has 23,381 actions, so q = 5,845 and the last row (a Lean rejection) is outside the 4 blocks.
    # Q1 and Q4 rates of C and R (4.7%, 0.3%, 18.1%, 47.9%): docs/EXPERIMENTS.md,
    # "C result: curriculum order raises TRAIN acceptance and narrows the policy, 19 October 2026 IST".
    # R rates of all quarters: docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST".
    # Counts, and C rates of Q2 and Q3: the same recount section; recount in .private/ops/report_recount_20261019_v1/
    c_act, c_fe = 5845, (274, 272, 95, 18)
    r_act, r_fe = 5935, (1077, 396, 1105, 2842)
    # "C result": C has 23,381 actions and R 23,740.
    assert 4 * c_act + 1 == 23381 and 4 * r_act == 23740
    assert [round(100 * k / c_act, 1) for k in c_fe[::3]] == [4.7, 0.3]
    assert [round(100 * k / r_act, 1) for k in r_fe] == [18.1, 6.7, 18.6, 47.9]
    # (c) Mean generated tokens per action, same quarters.
    # Same sources as (b); C Q1 and Q4 are stated as 56.3 and 10.4 in "C result".
    c_tok = (56.3459366980325, 46.0590248075278, 22.402737382378103, 10.442942686056458)
    r_tok = (93.66604886267902, 44.109688289806236, 38.71524852569503, 38.54625105307498)
    assert [round(x, 1) for x in c_tok[::3]] == [56.3, 10.4]
    # c_dy lifts the direct C label off the x axis in (b).
    for ax, c_y, r_y, c_dy in ((b, [100 * k / c_act for k in c_fe], [100 * k / r_act for k in r_fe], 2.5),
                               (c, c_tok, r_tok, 0)):
        for ys, colour, name, dy in ((c_y, RL, "C", c_dy), (r_y, DROP, "R", 0)):
            ax.plot(range(4), ys, "-o", color=colour, ms=3.5, lw=1.4)
            ax.text(3.15, ys[-1] + dy, name, color=colour, va="center", fontsize=7)
        ax.set_xticks(range(4), quarters)
        ax.set_xlim(-0.3, 3.45)
        ax.set_xlabel("Quarter of training actions")
    b.set_ylim(0, 52)
    b.set_ylabel("Format errors (% of actions)")
    label(b, "b")
    c.set_ylim(0, 100)
    c.set_ylabel("Mean tokens per action")
    label(c, "c")
    save(fig, "oct19_curriculum")


def fig_oct19_actions():
    """Status of every model action on the 164-theorem selection set, for E0, E7 and E6 (exploratory)."""
    parts = (
        ("Format error", DROP, "white"),
        ("Lean error, no tactic applied", "#6E6E6E", "white"),
        ("Some tactics applied, then failure", GREY, "#272727"),
        ("Valid action, goals remain", PARENT, "white"),
        ("No progress or forbidden", LIGHT, "#272727"),
        ("Proof closed", RL, "white"),
    )
    e0 = {
        # docs/EXPERIMENTS.md, "E7 result: R on the selection set, 19 October 2026 IST" (95.8 tokens)
        "total": 1953, "format_error": 373, "rejected": 1411, "tokens": 95.83922171018945,
        # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST"
        "partial": 123,
        # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST";
        # recount in .private/ops/report_recount_20261019_v1/
        "changed": 32, "no_progress": 12, "forbidden": 1, "accepted": 1,
    }
    e7 = {
        # docs/EXPERIMENTS.md, "E7 result: R on the selection set, 19 October 2026 IST" (34.6 tokens)
        "total": 1963, "format_error": 1288, "rejected": 468, "tokens": 34.61079979623026,
        # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST"
        "partial": 191,
        # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST";
        # recount in .private/ops/report_recount_20261019_v1/
        "changed": 13, "no_progress": 2, "forbidden": 0, "accepted": 1,
    }
    e6 = {
        # docs/EXPERIMENTS.md, "E6 result: filtered RL on the selection set, 19 October 2026 IST" (30.8 tokens)
        "total": 1948, "format_error": 18, "rejected": 1636, "tokens": 30.777207392197127,
        # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST"
        "partial": 283,
        # docs/EXPERIMENTS.md, "Report recount of the 18 and 19 October results, 19 October 2026 IST";
        # recount in .private/ops/report_recount_20261019_v1/
        "changed": 5, "no_progress": 2, "forbidden": 0, "accepted": 4,
    }
    models = (("S (E0), n = 1,953 actions", e0), ("R (E7), n = 1,963", e7), ("RL_filtered (E6), n = 1,948", e6))
    fig, ax = plt.subplots(figsize=(147 * MM, 45 * MM))
    for i, (name, m) in enumerate(models):
        counts = (m["format_error"], m["rejected"], m["partial"], m["changed"],
                  m["no_progress"] + m["forbidden"], m["accepted"])
        assert sum(counts) == m["total"], name
        left = 0.0
        for (part, colour, ink), k in zip(parts, counts):
            w = 100 * k / m["total"]
            ax.barh(i, w, left=left, color=colour, height=0.6, label=part if i == 0 else None)
            if w >= 6:
                ax.text(left + w / 2, i, f"{w:.0f}%", ha="center", va="center", color=ink, fontsize=7)
            left += w
        ax.text(101.5, i, f"{m['tokens']:.1f}", va="center", fontsize=7)
    ax.text(101.5, -0.45, "Mean tokens\nper action", va="bottom", fontsize=7)
    ax.set_yticks(range(len(models)), [m[0] for m in models])
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(0, 100)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Share of model actions (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3)
    save(fig, "oct19_actions")


def fig_oct20_why():
    """Why the TRAIN gain does not reach held-out theorems: tactic application, format-error causes, proof length."""
    # src: docs/EXPERIMENTS.md, "Analysis: why RL raises TRAIN acceptance without a held-out gain, 20 October 2026 IST"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(165 * MM, 58 * MM),
                                  gridspec_kw={"width_ratios": [1.2, 1.15, 1.25], "wspace": 0.55})
    # (a) Episodes in which at least one tactic applies, of all episodes. Source: src, Result 3.
    runs = (("S\nTRAIN", 1199, 2024, PARENT), ("S\nheld-out", 105, 326, PARENT), ("RL_filt.\nheld-out", 183, 328, RL))
    for i, (name, k, n, colour) in enumerate(runs):
        p, lo, hi = wilson(k, n)
        a.bar(i, 100 * p, color=colour, width=0.6)
        a.errorbar(i, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="#272727",
                   capsize=2, elinewidth=0.8, lw=0)
        a.text(i, 100 * hi + 2, f"{k}/{n}", ha="center", va="bottom", fontsize=6.5)
    a.set_xticks(range(3), [r[0] for r in runs], fontsize=6.5)
    a.set_ylim(0, 75)
    a.set_ylabel("Attempts with a tactic applied (%)")
    label(a, "a")
    # (b) Format errors by cause, as a share of all model actions on the selection set.
    # Format errors (cap, over 4 tactics, other): src, "Action limits". Action totals: oct19_actions above.
    causes = (("192-token cap", DROP), ("More than 4 tactics", GREY), ("Other malformed", LIGHT))
    models = (("S (E0)", (320, 44, 9), 373, 1953), ("R (E7)", (20, 1257, 11), 1288, 1963),
              ("RL_filt. (E6)", (1, 10, 7), 18, 1948))
    for i, (name, parts, total, actions) in enumerate(models):
        assert sum(parts) == total, name
        bottom = 0.0
        for (cause, colour), k in zip(causes, parts):
            h = 100 * k / actions
            b.bar(i, h, bottom=bottom, color=colour, width=0.6, label=cause if i == 0 else None)
            bottom += h
        b.text(i, bottom + 1.5, f"{total}/{actions}", ha="center", va="bottom", fontsize=6.5)
    b.set_xticks(range(3), [m[0] for m in models], fontsize=6.5)
    b.set_ylim(0, 80)
    b.set_ylabel("Format errors (% of actions)")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.5)
    label(b, "b")
    # (c) Accepted episodes by the action that closes the proof. Source: src, Result 5.
    s_close = (19, 18, 10, 14, 11, 12)
    f_close = (1627, 258, 90, 50, 34, 23)
    assert sum(s_close) == 84 and sum(f_close) == 2082
    x = range(1, 7)
    c.bar([v - 0.2 for v in x], [100 * k / 84 for k in s_close], width=0.4, color=PARENT,
          label="S, TRAIN (84 proofs)")
    c.bar([v + 0.2 for v in x], [100 * k / 2082 for k in f_close], width=0.4, color=RL,
          label="RL_filtered training (2,082)")
    c.set_xticks(list(x))
    c.set_ylim(0, 105)
    c.set_xlabel("Closing action")
    c.set_ylabel("Accepted attempts (%)")
    c.legend(loc="upper right", fontsize=6.5)
    label(c, "c")
    save(fig, "oct20_why")


# ---------------------------------------------------------------------------
# Class figures: attempts and accepted proofs for each MDP version, in time order.
# Slide size (16:9) and larger type. Sources, keyed in the comments:
#   G3 = `git show 8fc8423:docs/results/03_grpo_proof_pilots.md`
#   LD = artifacts/notes/2026-10-08_lean_direction_review.md, "Exp 3 failure breakdown"
#   L0 = artifacts/notes/2026-10-09_phase0_ledger.md, "train200_v3 done" and "Failure taxonomy"
#   E  = docs/EXPERIMENTS.md (entry named in each comment)
#   O  = .private/ops/report_recount_20261019_v1/out/
# Version 2 never ran and version 2.1 ran no training, so neither has a bar.
# The 13 October final EXP-023 run used environment v2.2 (E, "Environment and learner: environment v2.2").
# ---------------------------------------------------------------------------
VERSION_COLOURS = {"A": "#C8742A", "v1": "#14A08A", "v2.2": "#2F6FC4"}  # validated: dataviz validate_palette.js
VERSION_NAMES = {"A": "Version A\nwrite the whole proof at once",
                 "v1": "Version 1\none step at a time;\na Lean error ends the attempt",
                 "v2.2": "Version 2.2\nup to 4 steps at a time;\na Lean error can be retried"}
PROJECT = ("A small language model (Qwen 0.5B) learns to write Lean proofs of number-theory theorems. "
           "Lean checks each proof. Reward = 1 if Lean accepts the whole proof, otherwise 0.")
SLIDE = {"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10,
         "ytick.labelsize": 10, "legend.fontsize": 10}
PCT = mpl.ticker.PercentFormatter(decimals=0)


def header(fig, title):
    """Figure title plus the one-line project description, for slides."""
    fig.suptitle(title, x=0.01, y=1.0, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.955, PROJECT, ha="left", va="top", fontsize=10, color="#555555")
    fig.text(0.01, 0.925, "Every count is a Lean verdict from our run records. The source of each number is "
             "cited in scripts/report/make_report_figures.py.", ha="left", va="top", fontsize=9,
             color="#777777", style="italic")


def fig_mdp_signal():
    """Training acceptance and mixed groups for every MDP version, in run order."""
    # (version, x label, accepted, attempts, mixed groups, groups or a note)
    runs = (
        # G3, Experiment 4 pilot: "128 training rollouts ... No sampled group contains both" (per arm, G = 4).
        ("A", "3 Oct\nmodel with no\nLean practice", 0, 128, 0, 32),
        # G3, Experiment 5: "The combined record counts 256 sampled proofs. None is accepted." No optimizer arm ran.
        ("A", "4 Oct\nsame model,\neasier theorems", 0, 256, None, "not trained:\nno proof to\nlearn from"),
        # L0: "sftfinal: 0/200 solved, 0/1,600 accepted"; "0 mixed groups of 200" (G = 8).
        ("A", "10 Oct\nafter practice on\nexample proofs", 0, 1600, 0, 200),
        # E, Decision log 2026-10-11, LeanDojo calibration table: seeds 20261014 and 20261015,
        # 8/204 + 2/204 accepted, 5/51 + 2/51 mixed (G = 4).
        ("v1", "11 Oct\nafter practice,\nnow step by step", 8 + 2, 204 + 204, 5 + 2, 51 + 51),
        # E, "Expanded number-theory preparation, 12 October 2026": whole-theorem stage, ordered arm, 155/528.
        # This run added one repair and an error penalty to v1. Mixed groups for this stage are not recorded.
        ("v1", "12 Oct\none retry allowed\nafter an error", 155, 528, None, "not\nrecorded"),
        # O/p9_exp023.json arms.A.run_json_counts (668/1,136); E, "EXP-023 saved-question recount
        # outcome": "Training has 142 groups per arm. Mixed-success groups: A 91" (G = 8).
        ("v2.2", "13 Oct\ntheorems ordered\neasy to hard", 668, 1136, 91, 142),
        # O/p6_signal.json A.R.total and A.C.total (G = 4).
        ("v2.2", "18-19 Oct\nharder theorems,\nrandom order", 164, 4048, 81, 1012),
        ("v2.2", "19 Oct\nharder theorems,\neasy to hard", 255, 4048, 103, 1012),
    )
    spans = {"A": (0, 2), "v1": (3, 4), "v2.2": (5, 7)}
    with plt.rc_context(SLIDE):
        fig, (a, b) = plt.subplots(2, 1, figsize=(12.5, 8.8), sharex=True,
                                   gridspec_kw={"hspace": 0.3, "top": 0.78, "bottom": 0.15})
        header(fig, "In the whole-proof runs shown, no training attempt was correct. The step-by-step runs had correct ones")
        for i, (v, _, k, n, m, g) in enumerate(runs):
            colour = VERSION_COLOURS[v]
            a.bar(i, 100 * k / n, color=colour, width=0.62)
            a.text(i, 100 * k / n + 1.5, f"{k:,} of {n:,}", ha="center", va="bottom", fontsize=10)
            if m is None:
                b.text(i, 2, g, ha="center", va="bottom", fontsize=9.5, color="#606060", style="italic")
            else:
                b.bar(i, 100 * m / g, color=colour, width=0.62)
                b.text(i, 100 * m / g + 1.5, f"{m} of {g:,}", ha="center", va="bottom", fontsize=10)
        for ax in (a, b):
            for v, (lo, hi) in spans.items():
                ax.axvspan(lo - 0.5, hi + 0.5, color=VERSION_COLOURS[v], alpha=0.08, lw=0)
            ax.yaxis.set_major_formatter(PCT)
        for v, (lo, hi) in spans.items():
            a.text((lo + hi) / 2, 73, VERSION_NAMES[v], ha="center", va="bottom", fontsize=10.5,
                   color=VERSION_COLOURS[v], fontweight="bold")
        a.set_ylim(0, 72)
        a.set_ylabel("Proofs Lean accepted\n(% of attempts)")
        a.set_title("During training, how often was the model's proof correct?", loc="left", pad=62)
        b.set_ylim(0, 80)
        b.set_ylabel("Groups the model\ncan learn from (%)")
        b.set_title("How often did a group (4 or 8 attempts at one theorem) contain both a correct "
                    "and a wrong proof?\nOnly those groups change the model.", loc="left")
        b.set_xticks(range(len(runs)), [r[1] for r in runs], fontsize=9.5)
        fig.text(0.01, 0.005, "Each bar is one training run, in date order. The label under it says what that run "
                 "changed. The number above it counts correct proofs (top) or useful groups (bottom).",
                 ha="left", va="bottom", fontsize=9.5, color="#555555")
        save(fig, "fig_mdp_signal", png=True)


def fig_mdp_heldout():
    """Held-out result of each version: theorems proved and attempts accepted, before and after RL."""
    # (version, row label, theorems x attempts, (t0, t1, T0, T1) theorems proved, (a0, a1, N0, N1) attempts accepted)
    rows = (
        # G3, Experiment 4 validation table: "| Unchanged policy | 0 / 8 | 0 / 32 |", same after random-order GRPO.
        ("A", "3 Oct, untrained model", "8 theorems × 4 attempts", (0, 0, 8, 8), (0, 0, 32, 32)),
        # E, "EXP-020 validation recount, 11 October 2026": primary statements solved 13/392 and 6/392.
        # Attempts: cpu-angad formal_rl/interleaved_eval_20261010_v4/presentation_recount.json,
        # arms.{common_sft,grpo_3}.primary.categories.accepted = 44 and 21 of 392 x 8 = 3,136.
        ("A", "11 Oct, after practice on example proofs", "392 theorems × 8 attempts",
         (13, 6, 392, 392), (44, 21, 3136, 3136)),
        # E, Decision log 2026-10-11 (EXP-021 recount): "64 attempts across 32 statements and no accepted proof".
        ("A", "11 Oct, after training on its own correct proofs", "32 theorems × 2 attempts",
         (0, 0, 32, 32), (0, 0, 64, 64)),
        # E, "Fixed-mixture midterm completion": attempts 18/48 and 26/48; theorem coverage per seed
        # parent 2/3 and 3/3, RL 3/3 and 3/3, so 3 of 3 theorems are proved before and after.
        ("v1", "12 Oct, step by step", "3 theorems × 8 attempts × 2 seeds", (3, 3, 3, 3), (18, 26, 48, 48)),
        # E, "Expanded number-theory preparation, 12 October 2026": "Parent acceptance is 5 attempts on 3 roots;
        # ordered acceptance is 1 attempt on 1 root", 784 attempts on 392 roots.
        ("v1", "12 Oct, step by step, one retry", "392 theorems × 2 attempts", (3, 1, 392, 392), (5, 1, 784, 784)),
        # E, "EXP-023 saved-question recount outcome": W 258/1,136 and 59/142; A 283/1,136 and 53/142.
        ("v2.2", "13 Oct, theorems of unseen types", "142 theorems × 8 attempts",
         (59, 53, 142, 142), (258, 283, 1136, 1136)),
        # O/p6_signal.json B.runs.E0_S and E7_R_main: 1 of 163 recorded theorems, 1/326; 1 of 164, 1/328.
        ("v2.2", "18-19 Oct, harder theorems", "164 theorems × 2 attempts", (1, 1, 163, 164), (1, 1, 326, 328)),
        # O/p6_signal.json B.runs.dev_S and dev_R: 0 of 8 theorems, 0/32 attempts each.
        ("v2.2", "18 Oct, test theorems", "8 theorems × 4 attempts", (0, 0, 8, 8), (0, 0, 32, 32)),
    )
    names = {"A": "Version A", "v1": "Version 1", "v2.2": "Version 2.2"}

    def frac(k, n):
        return f"{k:,} of {n:,}"

    def dumbbell(ax, y, colour, k0, k1, n0, n1):
        x0, x1 = 100 * k0 / n0, 100 * k1 / n1
        ax.plot([x0, x1], [y, y], color=colour, lw=2, alpha=0.5)
        ax.plot(x0, y, "o", ms=8, mfc="white", mec=colour, mew=2)
        ax.plot(x1, y, "o", ms=8, color=colour)
        text = f"{frac(k0, n0)}  →  {frac(k1, n1)}" if n0 != n1 else f"{k0:,} → {k1:,} of {n1:,}"
        if max(x0, x1) > 60:
            ax.text(min(x0, x1) - 3, y, text, ha="right", va="center", fontsize=10)
        else:
            ax.text(max(x0, x1) + 3, y, text, va="center", fontsize=10)

    with plt.rc_context(SLIDE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(14, 7.6), sharey=True,
                                   gridspec_kw={"top": 0.80, "bottom": 0.14, "wspace": 0.12, "left": 0.24})
        header(fig, "On test theorems, RL never raised the number of theorems proved")
        ys = list(range(len(rows) + 1, 1, -1))
        for y, (v, run, size, th, at) in zip(ys, rows):
            colour = VERSION_COLOURS[v]
            dumbbell(a, y, colour, th[0], th[1], th[2], th[3])
            dumbbell(b, y, colour, at[0], at[1], at[2], at[3])
            a.text(-4, y + 0.12, f"{names[v]}: {run}", ha="right", va="center", fontsize=10, color=colour)
            a.text(-4, y - 0.22, size, ha="right", va="center", fontsize=9, color="#666666")
        # O/p1g.json lease3: Kimina-Prover-Distill-0.6B, whole proof, 47 of 164 theorems, 86 of 1,312 attempts.
        for ax, k, n in ((a, 47, 164), (b, 86, 1312)):
            ax.plot(100 * k / n, 1, "D", ms=8, color="#555555")
            ax.text(100 * k / n + 3, 1, frac(k, n), va="center", fontsize=10, color="#555555")
            ax.axhline(1.5, color=LIGHT, lw=0.8)
            ax.set_xlim(-2, 105)
            ax.xaxis.set_major_formatter(PCT)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
        a.text(-4, 1.12, "Comparison: Kimina 0.6B, a model built for proofs", ha="right", va="center",
               fontsize=10, color="#555555")
        a.text(-4, 0.78, "164 theorems × 8 attempts", ha="right", va="center", fontsize=9, color="#666666")
        a.set_yticks([])
        a.set_ylim(0.4, len(rows) + 1.6)
        a.set_title("New theorems proved\n(at least one attempt accepted)", loc="left")
        b.set_title("Attempts accepted\n(every attempt counts)", loc="left")
        a.set_xlabel("Share of theorems")
        b.set_xlabel("Share of attempts")
        b.plot([], [], "o", ms=8, mfc="white", mec="#555555", mew=2, ls="", label="before RL training")
        b.plot([], [], "o", ms=8, color="#555555", ls="", label="after RL training")
        b.legend(loc="lower right")
        fig.text(0.01, 0.01, "Accepted attempts can rise while theorems proved stays flat or falls: the model then "
                 "proves the same theorems more often. On 12 Oct (3 theorems) and 13 Oct, attempts rose; "
                 "theorems did not.", ha="left", va="bottom", fontsize=9.5, color="#555555")
        save(fig, "fig_mdp_heldout", png=True)


def hbars(ax, cats, series, title, total_label):
    """Horizontal bars, one group per category, one bar per series; labels give the counts."""
    h = 0.8 / len(series)
    for j, (name, counts, n, colour, fill) in enumerate(series):
        for i, k in enumerate(counts):
            y = len(cats) - 1 - i + (len(series) - 1 - 2 * j) * h / 2
            ax.barh(y, 100 * k / n, height=h * 0.9, color=colour if fill else "white",
                    edgecolor=colour, lw=1.2)
            ax.text(100 * k / n + 1, y, f"{k:,}", va="center", fontsize=9.5)
    ax.set_yticks(range(len(cats) - 1, -1, -1), cats)
    ax.set_title(title, loc="left")
    ax.set_xlabel(total_label)
    ax.xaxis.set_major_formatter(PCT)
    if len(series) > 1:
        ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c if f else "white", ec=c) for _, _, _, c, f in series],
                  [s[0] for s in series], loc="lower right")


def fig_mdp_failures():
    """Where attempts fail, for each version: the failure that motivated the next change."""
    ca, c1, c2 = VERSION_COLOURS["A"], VERSION_COLOURS["v1"], VERSION_COLOURS["v2.2"]
    with plt.rc_context(SLIDE):
        fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.6),
                                gridspec_kw={"hspace": 0.6, "wspace": 0.85, "top": 0.84})
        header(fig, "Why each version failed, and what the next version changed")
        # (a) LD: 63 attempts of the unchanged model: 57 parse/structure, 3 empty, 3 sorry, 0 reach the mathematics.
        cats = ("Lean could not read it", "Empty proof", "Skipped the proof\n(sorry)", "Lean checked the math")
        counts = (57, 3, 3, 0)
        assert sum(counts) == 63
        hbars(axs[0, 0], cats, (("untrained model", counts, 63, ca, True),),
              "(a) Version A, untrained model:\nmost proofs are not valid Lean", "Share of 63 attempts")
        axs[0, 0].set_xlim(0, 105)
        # (b) L0, "Failure taxonomy, sftfinal on train200_v3": first error of 1,600 attempts.
        cats = ("Used a lemma that\ndoes not exist", "A rewrite step failed", "Proof too long\n(256-token limit)",
                "Lean could not read it", "Other")
        named = (582, 329, 253, 180)
        counts = named + (1600 - sum(named),)
        hbars(axs[0, 1], cats, (("after supervised training", counts, 1600, ca, True),),
              "(b) Version A, after supervised training: mostly\nvalid Lean, but invented lemmas. 0 of 1,600 correct",
              "Share of 1,600 attempts (first error)")
        axs[0, 1].set_xlim(0, 50)
        # (c) E, "Expanded number-theory preparation, 12 October 2026": terminal categories of
        # 784 validation attempts, parent/ordered.
        cats = ("Lean could not read it", "Unknown name", "Wrong type", "Proof step failed",
                "Lean's error message\nwas lost", "Went in a circle\n(same state again)")
        parent = (186, 136, 126, 227, 63, 6)
        ordered = (127, 80, 77, 214, 210, 46)
        hbars(axs[1, 0], cats, (("before RL", parent, 784, c1, False), ("after RL", ordered, 784, c1, True)),
              "(c) Version 1: fewer syntax errors, but more lost\nmessages and loops. Proofs: 5 → 1 of 784",
              "Share of 784 test attempts")
        axs[1, 0].set_xlim(0, 50)
        # (d) O/p5_errors.json runs.E0_S.status and runs.E7_R_main.status: every model action
        # on the selection set. "Step kept" = partial + changed; "other" = no_progress + forbidden_construct.
        cats = ("Broke the answer format\n(more than 4 steps at once)", "Lean rejected the step",
                "Step worked,\nproof not finished", "Other", "Proof accepted")
        s_counts = (373, 1411, 123 + 32, 12 + 1, 1)
        r_counts = (1288, 468, 191 + 13, 2 + 0, 1)
        assert sum(s_counts) == 1953 and sum(r_counts) == 1963
        hbars(axs[1, 1], cats, (("before RL", s_counts, 1953, c2, False), ("after RL", r_counts, 1963, c2, True)),
              "(d) Version 2.2: after RL, the model broke the\nformat more often. Proofs: 1 → 1",
              "Share of about 1,960 model steps")
        axs[1, 1].set_xlim(0, 90)
        save(fig, "fig_mdp_failures", png=True)


def fig_mdp_pmix_measured():
    """Measured mixed-group share against Equation pmix, one point per training run."""
    # (label, version, accepted, attempts, mixed, groups, G); sources as in fig_mdp_signal.
    pts = (
        ("3 Oct", "A", 0, 128, 0, 32, 4),
        ("10 Oct", "A", 0, 1600, 0, 200, 8),
        ("11 Oct", "v1", 10, 408, 7, 102, 4),
        ("18-19 Oct, random order", "v2.2", 164, 4048, 81, 1012, 4),
        ("19 Oct, curriculum", "v2.2", 255, 4048, 103, 1012, 4),
        # O/p6_signal.json A.RL_filtered.total: 62 TRAIN theorems chosen by pass rate.
        ("19 Oct, only theorems it\nsometimes proves", "v2.2", 2082, 4048, 207, 1012, 4),
        ("13 Oct, easy-to-hard course", "v2.2", 668, 1136, 91, 142, 8),
    )
    with plt.rc_context(SLIDE):
        fig, ax = plt.subplots(figsize=(10.5, 6.8), gridspec_kw={"top": 0.87, "bottom": 0.2})
        header(fig, "The model learns only when some attempts pass and some fail")
        ps = [i / 1000 for i in range(1001)]
        for g, ls in ((4, "-"), (8, "--")):
            ax.plot([100 * p for p in ps], [100 * (1 - p**g - (1 - p) ** g) for p in ps], color="#888888",
                    lw=1.4, ls=ls, label=f"expected with {g} attempts per theorem,\nif all theorems were equally hard")
        # Label positions in percent; the four runs near the origin get leader lines.
        where = {"3 Oct": None, "10 Oct": (13, 0), "11 Oct": (13, 7), "18-19 Oct, random order": (13, 14),
                 "19 Oct, curriculum": (13, 21), "19 Oct, only theorems it\nsometimes proves": (53, 13),
                 "13 Oct, easy-to-hard course": (61, 66)}
        names = {"A": "Version A", "v1": "Version 1", "v2.2": "Version 2.2"}
        for name, v, k, n, m, g, _ in pts:
            x, y = 100 * k / n, 100 * m / g
            ax.plot(x, y, "o", ms=9, color=VERSION_COLOURS[v])
            if where[name] is None:
                continue
            text = "Version A, 3 and 10 Oct: no correct proof, nothing to learn" if name == "10 Oct" \
                else f"{names[v]}, {name}"
            ax.annotate(text, (x, y), xytext=where[name], fontsize=9.5, va="center", color=VERSION_COLOURS[v],
                        arrowprops={"arrowstyle": "-", "color": VERSION_COLOURS[v], "lw": 0.6} if x < 10 else None)
        ax.set_xlim(-2, 100)
        ax.set_ylim(-3, 102)
        ax.xaxis.set_major_formatter(PCT)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_xlabel("Training attempts that Lean accepted")
        ax.set_ylabel("Groups the model can learn from")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
        save(fig, "fig_mdp_pmix_measured", png=True)


# Simple class figures: one message each, large type. Same sources as the detailed figures above.
BIG = {"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "xtick.labelsize": 14,
       "ytick.labelsize": 14, "legend.fontsize": 14}


def big_header(fig, title, sub=None):
    fig.suptitle(title, x=0.02, y=0.98, ha="left", fontsize=21, fontweight="bold")
    if sub:
        fig.text(0.02, 0.905, sub, ha="left", va="top", fontsize=14, color="#555555")


def fig_mdp_simple_story():
    """One column per version: what the model does, one number, the problem, the next change."""
    cols = (
        # Number: L0 "sftfinal: 0/200 solved, 0/1,600 accepted". 13 -> 6 of 392: E, "EXP-020 validation recount".
        ("A", "Version A", "Write the whole proof.\nLean checks it once.",
         "0 of 1,600", "attempts correct\n(200 practice theorems)",
         "Reward almost always 0.\nWhen RL did run, test theorems\nproved fell from 13 to 6 of 392.",
         "Next: let Lean check\none step at a time"),
        # Number: E, Decision log 2026-10-11, LeanDojo calibration, 8/204 + 2/204.
        # Problem: E, "Expanded number-theory preparation, 12 October 2026", opaque internal error 63/210 of 784.
        ("v1", "Version 1", "Write one step.\nLean checks each step.",
         "10 of 408", "attempts correct\n(51 practice theorems)",
         "Enough correct attempts to learn.\nBut one error ends the attempt,\nand Lean's message is often lost.",
         "Next: show the error,\nallow a retry"),
        # Number: O/p6_signal.json B.runs.E0_S and E7_R_main, 1 of 163 and 1 of 164 theorems.
        # Problem: O/p5_errors.json format_error 373 (S) and 1,288 (R).
        ("v2.2", "Version 2.2", "Write up to 4 steps.\nAn error can be retried.",
         "1 → 1 of 164", "new theorems proved\nbefore → after RL",
         "RL did not add new theorems.\nBroken-format steps rose\nfrom 373 to 1,288 (of ~1,960).",
         "Open question:\nwhat would help?"),
    )
    with plt.rc_context(BIG):
        fig = plt.figure(figsize=(13.33, 7.5))
        big_header(fig, "Three ways to set up the problem, and why each one failed",
                   "A small model (Qwen 0.5B) writes Lean proofs. Lean checks them. Reward = 1 for a correct proof, else 0.")
        for i, (v, name, how, number, unit, problem, nxt) in enumerate(cols):
            c = VERSION_COLOURS[v]
            x = 0.04 + i * 0.325
            ax = fig.add_axes([x, 0.06, 0.27, 0.78])
            ax.axis("off")
            ax.add_patch(mpl.patches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.0,rounding_size=0.04",
                                                    fc=c, alpha=0.08, ec="none", transform=ax.transAxes))
            ax.text(0.5, 0.94, name, ha="center", va="top", fontsize=20, fontweight="bold", color=c)
            ax.text(0.5, 0.84, how, ha="center", va="top", fontsize=14)
            ax.text(0.5, 0.64, number, ha="center", va="center", fontsize=32, fontweight="bold", color=c)
            ax.text(0.5, 0.53, unit, ha="center", va="top", fontsize=13, color="#555555")
            ax.text(0.5, 0.40, problem, ha="center", va="top", fontsize=13.5)
            ax.text(0.5, 0.10, nxt, ha="center", va="center", fontsize=13.5, fontstyle="italic", color=c)
            if i < 2:
                fig.patches.append(mpl.patches.FancyArrowPatch((x + 0.275, 0.45), (x + 0.32, 0.45),
                                   transform=fig.transFigure, arrowstyle="-|>", mutation_scale=25,
                                   color="#888888", lw=2))
        save(fig, "fig_mdp_simple_story", png=True)


def fig_mdp_simple_version_a():
    """Version A after practice on example proofs: why the 1,600 attempts failed."""
    # L0, "Failure taxonomy, sftfinal on train200_v3": first error of 1,600 attempts; 0 accepted.
    rows = (("Used a lemma that does not exist", 582), ("A rewrite step failed", 329),
            ("Proof too long", 253), ("Lean could not read it", 180), ("Other errors", 256),
            ("Correct proof", 0))
    assert sum(k for _, k in rows) == 1600
    c = VERSION_COLOURS["A"]
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(figsize=(13.33, 7.5), gridspec_kw={"top": 0.8, "left": 0.3, "right": 0.95})
        big_header(fig, "Version A: 0 of 1,600 whole proofs were correct",
                   "The model wrote 8 proofs for each of 200 theorems. Every one failed, so RL had nothing to learn from.")
        for i, (name, k) in enumerate(rows):
            y = len(rows) - 1 - i
            ax.barh(y, k, color=c if k else "white", edgecolor=c, height=0.65)
            ax.text(k + 12, y, f"{k:,}", va="center", fontsize=15, fontweight="bold" if not k else None)
        ax.set_yticks(range(len(rows) - 1, -1, -1), [r[0] for r in rows])
        ax.set_xlim(0, 680)
        ax.set_xlabel("Number of attempts (out of 1,600)")
        save(fig, "fig_mdp_simple_version_a", png=True)


def before_after(ax, title, before, after, totals, unit, colour, note=None, ymax=115):
    """Two big bars, before and after RL, with the counts written on them."""
    (n0, n1) = totals
    ax.bar([0, 1], [100 * before / n0, 100 * after / n1], color=["white", colour],
           edgecolor=colour, lw=2, width=0.6)
    for x, k, n in ((0, before, n0), (1, after, n1)):
        ax.text(x, 100 * k / n + ymax / 60, f"{k:,} of {n:,}", ha="center", va="bottom", fontsize=15,
                fontweight="bold")
    ax.set_xticks([0, 1], ["Before RL", "After RL"])
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel(unit)
    ax.set_title(title, loc="left", pad=14)
    if note:
        ax.text(0.5, -0.2, note, transform=ax.transAxes, ha="center", va="top", fontsize=13, color="#555555")


def fig_mdp_simple_version_1():
    """Version 1: theorems proved before and after RL, on a familiar set and on a test set."""
    c = VERSION_COLOURS["v1"]
    with plt.rc_context(BIG):
        fig, (a, b) = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True,
                                   gridspec_kw={"top": 0.74, "bottom": 0.2, "wspace": 0.3})
        big_header(fig, "Version 1: more theorems proved on familiar ones, fewer on new ones",
                   "Lean checks one step at a time. Two separate Version 1 runs; each bar counts theorems "
                   "proved at least once.")
        # E, "Fixed-mixture midterm completion": "| Original native roots | 15/128 | 9/128 | 7/32 | 4/32 |"
        # (RL, parent). The catalogue calls native roots "a training-domain diagnostic".
        before_after(a, "32 theorems from the same source\nas training (4 attempts each)", 4, 7, (32, 32),
                     "Share of theorems proved", c, "Up by 3 theorems", ymax=30)
        # E, "Expanded number-theory preparation, 12 October 2026": 784 attempts on 392 roots;
        # parent 5 attempts on 3 roots, ordered RL 1 attempt on 1 root. This run allowed one retry.
        before_after(b, "392 test theorems never trained on\n(2 attempts each, later run)", 3, 1, (392, 392),
                     "", c, "Down by 2 theorems", ymax=30)
        save(fig, "fig_mdp_simple_version_1", png=True)


def fig_mdp_simple_version_22():
    """Version 2.2 on 164 harder theorems: no new theorem; more format errors."""
    c = VERSION_COLOURS["v2.2"]
    with plt.rc_context(BIG):
        fig, (a, b) = plt.subplots(1, 2, figsize=(13.33, 7.5), gridspec_kw={"top": 0.76, "bottom": 0.2, "wspace": 0.35})
        big_header(fig, "Version 2.2: after RL, more broken answers and no new theorems",
                   "Test: 164 harder theorems, 2 attempts each. The model writes up to 4 steps at a time.")
        # O/p6_signal.json B.runs.E0_S (1 of 163 theorems) and E7_R_main (1 of 164).
        a.bar([0, 1], [100 * 1 / 163, 100 * 1 / 164], color=["white", c], edgecolor=c, lw=2, width=0.6)
        for x, (k, n) in enumerate(((1, 163), (1, 164))):
            a.text(x, 100 * k / n + 2, f"{k} of {n}", ha="center", va="bottom", fontsize=15, fontweight="bold")
        a.set_xticks([0, 1], ["Before RL", "After RL"])
        a.set_ylim(0, 115)
        a.yaxis.set_major_formatter(PCT)
        a.set_ylabel("Share of theorems")
        a.set_title("Theorems proved", loc="left")
        a.text(0.5, -0.2, "Same: 1 theorem before and after", transform=a.transAxes, ha="center", va="top",
               fontsize=13, color="#555555")
        # O/p5_errors.json runs.E0_S.status.format_error = 373 of 1,953 steps; E7_R_main 1,288 of 1,963.
        a2 = b
        a2.bar([0, 1], [100 * 373 / 1953, 100 * 1288 / 1963], color=["white", c], edgecolor=c, lw=2, width=0.6)
        for x, (k, n) in enumerate(((373, 1953), (1288, 1963))):
            a2.text(x, 100 * k / n + 2, f"{k:,} of {n:,}", ha="center", va="bottom", fontsize=15, fontweight="bold")
        a2.set_xticks([0, 1], ["Before RL", "After RL"])
        a2.set_ylim(0, 115)
        a2.yaxis.set_major_formatter(PCT)
        a2.set_ylabel("Share of steps")
        a2.set_title("Steps with a broken answer format", loc="left")
        a2.text(0.5, -0.2, "Up: mostly more than 4 steps at once", transform=a2.transAxes, ha="center",
                va="top", fontsize=13, color="#555555")
        save(fig, "fig_mdp_simple_version_22", png=True)


MDP_FIGURES = (fig_mdp_signal, fig_mdp_heldout, fig_mdp_failures, fig_mdp_pmix_measured,
               fig_mdp_simple_story, fig_mdp_simple_version_a, fig_mdp_simple_version_1, fig_mdp_simple_version_22)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--mdp"]:
        for f in MDP_FIGURES:
            f()
        print("wrote", sorted(p.name for p in OUT.glob("fig_mdp_*")))
        sys.exit(0)
    fig_pmix()
    fig_rlp()
    fig_interleaved()
    fig_mixed()
    fig_curriculum()
    fig_probe()
    fig_oct19_heldout()
    fig_oct19_rl_filtered()
    fig_oct19_curriculum()
    fig_oct19_actions()
    fig_oct20_why()
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
