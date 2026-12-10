"""Fit a frozen-feature Lean completion value head and test it by theorem group."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from grader_pilot import ACTOR, Generator, read_rows, write_row
from whole_proof_sft import digest_file, save


def value_data(source):
    states = {}
    for row in read_rows(source / "measurements.jsonl"):
        if row["stage"] != "lookahead":
            continue
        key = row["id"], row["arm"]
        commit = row["decision"]
        tokens = row["context_token_ids"] + commit["prefix_ids"]
        state = states.setdefault(key, {"id": row["id"], "arm": row["arm"], "tokens": tokens,
                                  "action_length": len(commit["action_token_ids"]), "accepted": 0, "attempts": 0})
        if state["tokens"] != tokens:
            raise ValueError("A measured state changed across continuation attempts")
        state["attempts"] += 1
        state["accepted"] += row["verdict"]["status"] == "accepted"
    groups = {row["id"]: row["group"] for row in read_rows(source / "values.jsonl")}
    for state in states.values():
        state["group"] = groups[state["id"]]
    return list(states.values())


def features(actor, rows):
    vectors = []
    with torch.inference_mode():
        for row in rows:
            tokens = torch.tensor([row["tokens"]], dtype=torch.long, device="cuda")
            output = actor.model(input_ids=tokens, use_cache=False, output_hidden_states=True,
                                 logits_to_keep=1, return_dict=True)
            hidden = output.hidden_states[-1][0, -1].double().cpu()
            vectors.append(F.normalize(hidden, dim=0))
    stacked = torch.stack(vectors)
    if not torch.isfinite(stacked).all():
        raise RuntimeError("Non-finite value model features")
    return stacked


def fit(x, successes, attempts, penalty):
    head = nn.Linear(x.shape[1], 1, dtype=torch.float64)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        score = head(x).flatten()
        loss = (F.softplus(score) * attempts - successes * score).sum() / attempts.sum()
        loss = loss + penalty * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return head


def scores(p, k, n):
    clipped = min(1 - 1e-8, max(p, 1e-8))
    brier = (k * (1 - p) ** 2 + (n - k) * p ** 2) / n
    log_loss = -(k * math.log(clipped) + (n - k) * math.log1p(-clipped)) / n
    return {"brier": brier, "log_loss": log_loss}


def cross_validate(run, states, x, length, k, n, config):
    groups = sorted({state["group"] for state in states})
    result = {}
    for group in groups:
        train = torch.tensor([state["group"] != group for state in states])
        test = [i for i, state in enumerate(states) if state["group"] == group]
        train_k, train_n = k[train], n[train]
        constant = ((train_k.sum() + 1) / (train_n.sum() + 2)).item()
        enough = 0 < train_k.sum().item() < train_n.sum().item()
        heads = {}
        if enough:
            for name, inputs in (("hidden", x), ("action_length", length)):
                heads[name] = float_predictions(fit(inputs[train], train_k, train_n, config["l2"]), inputs[test])
        result[group] = []
        for offset, i in enumerate(test):
            predictions = {"constant": constant}
            predictions.update({name: values[offset] for name, values in heads.items()})
            row = states[i]
            record = {"id": row["id"], "group": group, "arm": row["arm"], "accepted": row["accepted"],
                      "attempts": row["attempts"], "probabilities": predictions,
                      "scores": {name: scores(p, row["accepted"], row["attempts"]) for name, p in predictions.items()}}
            result[group].append(record)
            write_row(run / "out-of-fold.jsonl", record)
    aggregate = {}
    paired_groups = [group for group in groups if all(len(row["scores"]) == 3 for row in result[group])]
    for name in ("constant", "action_length", "hidden"):
        for metric in ("brier", "log_loss"):
            by_group = [sum(row["scores"][name][metric] for row in result[group]) / len(result[group])
                        for group in paired_groups]
            aggregate[f"{name}_{metric}"] = sum(by_group) / len(by_group) if by_group else None
    return {"groups": len(groups), "groups_with_paired_models": len(paired_groups), "state_scores": aggregate}


def float_predictions(head, x):
    with torch.no_grad():
        return head(x).sigmoid().flatten().tolist()


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    config = json.loads((Path(__file__).parent / "protocol.json").read_text())["lean_prm_fit"]
    source = root / config["expanded_source" if args.expanded else "progress_source"]
    run = root / ("train-lean-prm-expansion-20261203-a" if args.expanded else "train-lean-prm-20261203-a")
    binding = json.loads((source / "run-config.json").read_text())["actor"]
    adapter = root / "sft-20261203-a/adapter"
    if digest_file(adapter / "adapter_model.safetensors") != binding["adapter_sha256"]:
        raise ValueError("The labels use a different frozen SFT actor")
    run.mkdir()
    save(run / "run-config.json", {"config": config, "actor": binding, "slurm_job": os.environ["SLURM_JOB_ID"],
         "measurements_sha256": digest_file(source / "measurements.jsonl")})
    states = value_data(source)
    k = torch.tensor([row["accepted"] for row in states], dtype=torch.float64)
    n = torch.tensor([row["attempts"] for row in states], dtype=torch.float64)
    if len({row["group"] for row in states}) < 2 or not 0 < k.sum().item() < n.sum().item():
        report = {"fit": False, "reason": "Needs at least two groups and both completion outcomes in nonterminal states",
                  "states": len(states)}
        save(run / "summary.json", report)
        print(json.dumps(report), flush=True)
        return
    actor = Generator(ACTOR, binding["actor_revision"], adapter=adapter)
    try:
        x = features(actor, states)
    finally:
        actor.close()
    lengths = torch.tensor([[math.log1p(row["action_length"]) / math.log1p(config["length_scale"])]
                            for row in states], dtype=torch.float64)
    result = cross_validate(run, states, x, lengths, k, n, config)
    model = fit(x, k, n, config["l2"])
    torch.save(model.state_dict(), run / "completion-head.pt")
    report = {"fit": True, "states": len(states), "continuations": int(n.sum().item()), "accepted": int(k.sum().item()),
              "features": x.shape[1], "train_groups": sorted({row["group"] for row in states}), **result}
    save(run / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
