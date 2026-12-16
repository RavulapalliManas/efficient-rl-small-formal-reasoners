"""Regenerate the README figures with Python and Matplotlib."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
BLUE, INK, MUTED = "#184c87", "#172b45", "#526378"
ORANGE, GREEN, GRID = "#a54b13", "#17634c", "#dce4ed"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID,
})


def training_curves():
    run = json.loads((ROOT / "full-train/student/run.json").read_text())
    logs = [row for row in run["log_history"] if "loss" in row]
    validation = next(row for row in run["log_history"] if "eval_loss" in row)
    checkpoints = run["config"]["milestones"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.3), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.965, top=0.85, bottom=0.12, wspace=0.29, hspace=0.32)
    fig.text(0.09, 0.95, "How the model changed during training", fontsize=19, weight="bold")
    fig.text(0.09, 0.905, "B200 job 2264  ·  14,909 updates  ·  one pass through TRAIN", color=MUTED)
    metrics = [
        ("loss", "Answer-token loss ↓"),
        ("learning_rate", "Learning rate"),
        ("mean_token_accuracy", "Answer-token accuracy ↑"),
        ("grad_norm", "Gradient norm"),
    ]
    for ax, (metric, title) in zip(axes.flat, metrics):
        ax.set_title(title, loc="left", weight="bold", pad=8)
        for mark in checkpoints[:-1]:
            ax.axvline(mark["optimizer_step"], color=GRID, linestyle="--", linewidth=1)
        ax.yaxis.grid(color=GRID, linewidth=0.65, alpha=0.8)
        ax.set_axisbelow(True)
        ax.plot([row["step"] for row in logs], [row[metric] for row in logs],
                color=BLUE, marker="o", markersize=3, linewidth=1.8, label="Training log")
        ax.set_xlim(0, 15400)
        ax.set_xticks([0, 5000, 10000, 15000])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,.0f}"))
        ax.spines[["right", "top"]].set_visible(False)
    for ax, metric in ((axes[0, 0], "loss"), (axes[1, 0], "mean_token_accuracy")):
        ax.scatter(validation["step"], validation[f"eval_{metric}"], marker="D", s=38,
                   color=ORANGE, edgecolors="white", linewidths=0.7, zorder=4,
                   label="Held-out evaluation")
    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=False)
    axes[0, 1].set_ylim(bottom=0)
    axes[0, 1].yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n * 1e6:g}"))
    axes[0, 1].set_ylabel("× 10⁻⁶")
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.supxlabel("Optimizer updates", y=0.051, color=MUTED, fontsize=10)
    fig.text(0.965, 0.018, "Dashed lines mark the 25%, 50%, and 75% checkpoints.",
             ha="right", color=MUTED, fontsize=8)
    fig.savefig(OUT / "training-curves.png", dpi=180)
    plt.close(fig)


def proof_workflow():
    fig, ax = plt.subplots(figsize=(11.2, 4.65))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(0.032, 0.91, "How one proof attempt is scored", fontsize=19, weight="bold", va="center")
    ax.text(0.032, 0.835, "The evaluator repeats this workflow for each of the four attempts.",
            color=MUTED, va="center")

    def card(x, y, width, height, title, body, border, fill):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.007,rounding_size=0.015",
                                    facecolor=fill, edgecolor=border, linewidth=1.1))
        ax.text(x + 0.014, y + height - 0.045, title, weight="bold", va="top", fontsize=10.5)
        ax.text(x + 0.014, y + height - 0.103, body, va="top", fontsize=9, linespacing=1.3, color=MUTED)

    def arrow(a, b, color=MUTED):
        ax.add_patch(FancyArrowPatch(a, b, color=color, arrowstyle="-|>", mutation_scale=13,
                                     linewidth=1.35, shrinkA=0, shrinkB=0))

    card(0.032, 0.53, 0.185, 0.22, "Start in Lean", "Load the theorem and\nread the current goal.", BLUE, "#f2f7ff")
    card(0.268, 0.53, 0.185, 0.22, "Model proposes a move", "Use the goal and proof\nso far as context.", BLUE, "#f2f7ff")
    card(0.503, 0.53, 0.185, 0.22, "Lean checks the move", "Apply it and inspect\nthe resulting goal state.", BLUE, "#f2f7ff")
    card(0.769, 0.53, 0.197, 0.22, "Fresh Lean check", "Replay the complete proof\nand check its axioms.", GREEN, "#ebf7f1")
    card(0.268, 0.16, 0.420, 0.20, "Keep working while budget remains",
         "Return the new goal after progress, or the error after a failed move.",
         BLUE, "#f2f7ff")
    card(0.769, 0.16, 0.197, 0.20, "Record the outcome", "Count the attempt as solved\nif the fresh check passes.", GREEN, "#ebf7f1")
    arrow((0.224, 0.64), (0.260, 0.64))
    arrow((0.461, 0.64), (0.495, 0.64))
    arrow((0.696, 0.64), (0.760, 0.64), GREEN)
    ax.text(0.729, 0.685, "all goals\nclosed", color=GREEN, fontsize=8, ha="center")
    arrow((0.597, 0.521), (0.597, 0.368), BLUE)
    ax.text(0.610, 0.444, "goal open\nor error", color=BLUE, fontsize=8, va="center")
    arrow((0.355, 0.368), (0.355, 0.520), BLUE)
    arrow((0.866, 0.521), (0.866, 0.368), GREEN)
    arrow((0.696, 0.25), (0.760, 0.25), ORANGE)
    ax.text(0.729, 0.278, "limit hit", color=ORANGE, fontsize=8, ha="center")
    ax.text(0.032, 0.065, "Attempt limits  ·  16 turns  ·  128 tokens per move  ·  512 tokens total",
            color=INK, fontsize=10, weight="bold")
    fig.savefig(OUT / "proof-workflow.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    training_curves()
    proof_workflow()
