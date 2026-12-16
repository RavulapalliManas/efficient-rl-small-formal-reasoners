#!/usr/bin/env python3
"""Plot an Exp 4 run from its saved metrics and optional whole-proof DEV summary."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-summary", type=Path, help="Use a resumed evaluation summary")
    args = parser.parse_args()
    metrics_file = args.run / "metrics.jsonl"
    if metrics_file.is_file():
        metrics = [json.loads(line) for line in metrics_file.read_text().splitlines()]
    else:
        metrics = [row for path in sorted(args.run.glob("round-*/metrics.json"))
                   for row in json.loads(path.read_text())]
    if not metrics:
        parser.error("the run has no completed training rounds")
    terminal = [row for row in metrics if row["arm"] == "terminal"]
    teacher = [row for row in metrics if row["arm"] == "teacher"]
    rounds = sorted({row["round"] for row in metrics})
    colors = ("#385785", "#187c65")
    if args.dev_summary and not args.dev_summary.is_file():
        parser.error("the requested DEV summary does not exist")
    summary = args.dev_summary or args.run / "dev/summary.json"
    columns = 3 if summary.is_file() else 2
    fig, axes = plt.subplots(1, columns, figsize=(4.4 * columns, 4), layout="constrained")
    fig.suptitle("Exp 4 · Teacher rewards for Qwen2.5-0.5B", fontweight="bold")
    for arm, label, color in zip((terminal, teacher), ("Terminal reward", "Teacher reward"), colors):
        x = [row["round"] for row in arm]
        axes[0].plot(x, [row["informative_groups"] for row in arm], "o-", label=label, color=color)
        axes[1].plot(x, [row.get("completed", row["outcomes"].get("accepted", 0)) for row in arm], "o-", label=label, color=color)
    axes[1].plot([row["round"] for row in teacher], [row["teacher_positive"] for row in teacher],
                 "s--", label="Teacher bonuses", color="#ac6633")
    for i, (title, ylabel) in enumerate((("Groups with mixed rewards", "Theorem states"), ("Complete proofs and bonuses", "Sampled moves"))):
        axes[i].set(title=title, xlabel="Training round", ylabel=ylabel, xticks=rounds, ylim=(0, None))
        axes[i].grid(axis="y", alpha=.2)
        axes[i].legend(loc="best", frameon=False)
    starts = {}
    for row in metrics:
        if "phase" in row:
            starts.setdefault(row["phase"], row["round"])
    for transition in list(starts.values())[1:]:
        for ax in axes[:2]:
            ax.axvline(transition - .5, color="#777777", lw=1, alpha=.5)
    if summary.is_file():
        scores = json.loads(summary.read_text())["scores"]
        for index, (key, color) in enumerate(zip(("base", "trained"), colors)):
            result = scores[key]
            axes[2].bar([index - .16, index + .16],
                        [len(result["solved_at_1"]), len(result["solved_at_4"])], width=.3,
                        color=[color, color], alpha=.85)
        sft = scores.get("sft")
        sft_1 = len(sft["solved_at_1"]) if sft else 20
        sft_4 = len(sft["solved_at_4"]) if sft else 31
        axes[2].axhline(sft_1, ls=":", color="#50575e", label="SFT pass@1")
        axes[2].axhline(sft_4, ls="--", color="#50575e", label="SFT pass@4")
        axes[2].set(title="Teacher-free DEV", ylabel="Theorems solved",
                    xticks=[-.16, .16, .84, 1.16], xticklabels=["Terminal\n@1", "Terminal\n@4", "Teacher\n@1", "Teacher\n@4"])
        axes[2].legend(loc="best", frameon=False)
    fig.savefig(args.output, dpi=170)


if __name__ == "__main__":
    main()
