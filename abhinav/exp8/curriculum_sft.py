"""Supervised next-move practice on the exact starting states used by PPO."""
import json
import sqlite3
import sys

import torch

from ppo_smoke import predict, snapshot
from repeat_diagnostics import TextTokenizer
from rl_curriculum import FENCE, LR, ROUND_SIZE, save_weights

BATCH = 8


def examples(project, cases):
    sys.path.insert(0, str(project / "repo/scripts/train"))
    from rl_components.observations import render_observation
    from rl_components.actions import parse_action

    data = project / "full-train/data"
    manifest = json.loads((data / "manifest.json").read_text())
    rows = []
    with sqlite3.connect((data / "traces.sqlite3").as_uri() + "?mode=ro") as db:
        if json.loads(db.execute("SELECT value FROM meta WHERE key='inputs'").fetchone()[0]) != manifest["inputs"]:
            raise RuntimeError("TRAIN trace database does not match its manifest")
        for case in cases:
            problem = case["problem_id"]
            saved = db.execute("SELECT payload FROM results WHERE id=?", (problem,)).fetchone()
            proof = json.loads(saved[0])
            prefix = case["prefix"]
            steps = proof["steps"]
            current = steps[len(prefix)]
            if (proof["status"] != "verified" or proof["proof_id"] != case["proof_id"]
                    or [step["action"] for step in steps[:len(prefix)]] != prefix
                    or current["before"] != case["before"]):
                raise RuntimeError(f"TRAIN trace differs from the PPO state for {problem}")
            target = f"{FENCE}lean\n{current['action']}\n{FENCE}"
            parsed = parse_action(target, 1).get("tactics")
            if not parsed or parsed != parse_action(current["action"], 1).get("tactics"):
                raise RuntimeError(f"Verified target does not round-trip through the action parser for {problem}")
            rows.append(dict(problem_id=problem, proof_id=case["proof_id"], phase=case["phase"],
                             reference_step=len(prefix) + 1, target=target, case=case))

    return rows, render_observation


def run_sft(project, output, model, params, critic, tokenizer, cases):
    tok = TextTokenizer(tokenizer)
    rows, render_observation = examples(project, cases)
    for row in rows:
        case = row.pop("case")
        prefix = case["prefix"]
        task = dict(kind="whole", header=case["header"], given="")
        for omit in range(len(prefix) + 1):
            prompt = render_observation(task, prefix, case["before"], "", [], case["horizon"], 1, omit=omit)
            prompt_ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                                 tokenize=True, add_generation_prompt=True)
            if len(prompt_ids) <= 2048:
                break
        else:
            raise RuntimeError(f"No usable RL prompt for {case['problem_id']}")
        action_ids = tok.encode(row["target"], add_special_tokens=False)
        if not action_ids or len(prompt_ids) + len(action_ids) > 4096:
            raise RuntimeError(f"No usable SFT target for {case['problem_id']}")
        row.update(prompt=prompt, prompt_ids=prompt_ids, action_ids=action_ids)
    with (output / "sft-examples.jsonl").open("w") as stream:
        for row in rows:
            visible = {key: value for key, value in row.items() if key not in {"prompt_ids", "action_ids"}}
            stream.write(json.dumps(visible, ensure_ascii=False) + "\n")
    print(json.dumps(dict(event="sft_inputs_checked", states=len(rows))), flush=True)

    opt = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.0)
    with (output / "sft-metrics.jsonl").open("w") as log:
        for start in range(0, len(rows), BATCH):
            batch = rows[start:start + BATCH]
            token_count = sum(len(row["action_ids"]) for row in batch)
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for row in batch:
                _, logp = predict(model, critic, row["prompt_ids"], row["action_ids"])
                loss = -logp.sum() / token_count
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite supervised loss")
                loss.backward()
                loss_sum += float(loss.detach())
            norm = float(torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True))
            opt.step()
            metric = json.dumps(dict(event="sft_update", states_seen=start + len(batch), loss=loss_sum,
                                     target_tokens=token_count, gradient_norm=norm,
                                     phase=batch[-1]["phase"]))
            log.write(metric + "\n")
            log.flush()
            if (start + len(batch)) % ROUND_SIZE == 0 or start + len(batch) == len(rows):
                print(metric, flush=True)

    save_weights(output / "sft-start.safetensors", snapshot(params))
