#!/usr/bin/env python3
"""Recount saved DEV proofs and write a review table and two-panel chart."""
import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path

LABELS = {"sft": "Original SFT", "base": "Terminal-only RL", "trained": "Revised teacher RL"}
COLORS = ("#61758e", "#315b9b", "#128173")


def checked_scores(dev):
    root = dev.parent
    summary = json.loads(dev.read_text())
    panel = {row["problem_id"] for row in json.loads((root / "panel.json").read_text())["rows"]}
    if len(panel) != 96:
        raise RuntimeError("Expected the 96-theorem DEV panel")
    scores = {}
    for arm in LABELS:
        attempts = defaultdict(dict)
        with (root / f"{arm}.jsonl").open() as raw:
            for line in raw:
                row = json.loads(line)
                tries = attempts[row["problem_id"]]
                if row["slot"] in tries:
                    raise RuntimeError(f"Duplicate attempt in {arm}")
                tries[row["slot"]] = row["accepted"]
        if attempts.keys() != panel or any(set(v) != {1, 2, 3, 4} for v in attempts.values()):
            raise RuntimeError(f"Wrong theorem or attempt coverage in {arm}")
        first = sorted(pid for pid, v in attempts.items() if v[1])
        four = sorted(pid for pid, v in attempts.items() if any(v.values()))
        saved = summary["scores"][arm]
        if first != saved["solved_at_1"] or four != saved["solved_at_4"]:
            raise RuntimeError(f"DEV score recount differs for {arm}")
        scores[arm] = len(first), len(four)
    return scores


def svg_chart(output, scores, rounds, controls, heading="Revised teacher reward"):
    elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="365" viewBox="0 0 980 365" role="img">',
                f"<title>Exp 4 {escape(heading)} and whole-proof DEV scores</title>",
                '<rect width="980" height="365" fill="#f8fafc"/>']

    def label(x, y, text, size=14, color="#25364b", anchor="start"):
        elements.append(f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="{size}" '
                        f'fill="{color}" text-anchor="{anchor}">{escape(text)}</text>')

    def box(x, y, w, h, color):
        elements.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    label(32, 34, f"Exp 4 · {heading}", 23)
    label(32, 73, "DEV · Theorems solved out of 96", 16)
    label(522, 73, "TRAIN · Completed attempts by round", 16)
    for index, (arm, (first, four)) in enumerate(scores.items()):
        y = 115 + 69 * index
        label(32, y - 9, LABELS[arm])
        for value, offset in ((first, 0), (four, 23)):
            box(32, y + offset, value * 3.6, 15, COLORS[index])
            label(40 + value * 3.6, y + offset + 13, f"{value}  (@{1 if offset == 0 else 4})", 13)
    top, bottom = 103, 290
    max_y = max(1, *(r["completed"] for r in rounds + controls))
    for i in range(5):
        value = max_y * i / 4
        y = bottom - (bottom - top) * i / 4
        box(556, y, 376, 1, "#e0e7ee")
        label(550, y + 4, f"{value:.0f}", 12, anchor="end")
    for i, rows in enumerate((controls, rounds), 1):
        color = COLORS[i]
        points = [(558 + 53 * n, bottom - (bottom - top) * row["completed"] / max_y)
                  for n, row in enumerate(rows)]
        elements.append(f'<polyline points="{" ".join(f"{x},{y}" for x, y in points)}" '
                        f'fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in points:
            elements.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
        label(560 + 182 * (i - 1), 338, LABELS[("base", "trained")[i-1]], 13, color)
    for i in range(len(rounds)):
        label(558 + 53 * i, 310, str(i + 1), 12, anchor="middle")
    elements.append("</svg>")
    output.write_text("\n".join(elements) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "source", "dev"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--grpo", action="store_true", help="Label the new arm as GRPO")
    args = parser.parse_args()
    if args.grpo:
        LABELS.update(base="REINFORCE (leave-one-out)", trained="GRPO")
    heading = "Terminal-reward GRPO" if args.grpo else "Revised teacher reward"
    scores = checked_scores(args.dev)
    rounds = [json.loads(p.read_text()) for p in sorted(args.run.glob("round-*/metrics.json"))]
    controls = [next(r for r in json.loads(p.read_text()) if r["arm"] == "terminal")
                for p in sorted(args.source.glob("round-*/metrics.json"))]
    if len(rounds) != 8 or [r["states"] for r in rounds] != [r["states"] for r in controls]:
        raise RuntimeError("The training rounds do not cover the same theorem counts")
    svg_chart(args.run / "results.svg", scores, rounds, controls, heading)
    lines = [f"# {heading} results", "", "All three models attempted the same 96 DEV theorems.",
             "", "| Qwen2.5-0.5B checkpoint | Pass@1 | Pass@4 |", "| --- | ---: | ---: |"]
    for arm, (first, four) in scores.items():
        lines.append(f"| {LABELS[arm]} | {first}/96 ({first/96:.2%}) | {four}/96 ({four/96:.2%}) |")
    lines += ["", "![Whole-proof DEV scores and TRAIN completions](results.svg)", ""]
    if args.grpo:
        lines += ["| Round | TRAIN phase | States | REINFORCE completions | GRPO completions | GRPO mixed groups | GRPO updates |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
        for old, new in zip(controls, rounds):
            lines.append(f"| {new['round']} | {new['phase']} | {new['states']} | {old['completed']} | "
                         f"{new['completed']} | {new['informative_groups']} | {new['optimizer_updates']} |")
    else:
        lines += ["| Round | TRAIN phase | States | Terminal-only completed attempts | Revised teacher completed attempts | Teacher bonuses | Copies blocked |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
        for old, new in zip(controls, rounds):
            lines.append(f"| {new['round']} | {new['phase']} | {new['states']} | {old['completed']} | "
                         f"{new['completed']} | {new.get('bonused_attempts',0)} | {new.get('copied_fact_blocked',0)} |")
    (args.run / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:9]), flush=True)


if __name__ == "__main__":
    main()
