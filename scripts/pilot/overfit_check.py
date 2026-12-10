"""Known-answer tests of the path from an SFT policy to a Lean verdict, on a small subset of the SFT theorems.

references  Treat the SFT target of each theorem as a perfect generation. Take the Lean body as episode() takes it,
            and give it to Lean. Tokenizer and Lean only. No model.
replay      Teacher-forced pass over each row of the subset with the fitted adapter or with the frozen screen adapter,
            loaded as inference loads it. No cache.
decode      One pass without cache over each saved attempt of an arm. Compare each saved token with the tokens that
            the sampler of the screen keeps from the logits of this pass.
fit         Fit a new adapter on the SFT rows of the theorems, for many passes, with the SFT code and settings.
sample      One attempt for each theorem, greedy or with the sampling settings of the screen.
recount     Rebuild every count from the saved rows and give the registered label.

Four known answers. (1) Text and verifier: the body of a perfect generation is the stored reference, and Lean accepts
it. (2) Decoding with the fitted adapter: the sure prefix of a row is the run of its first target tokens that the
replay ranks first with at least the registered floor probability. An attempt with the same adapter starts with at
least this prefix. A sampled attempt does too: at a floor of 0.9 the sampler of the screen (temperature 0.65, top-p
0.9) keeps one token, because the top probability becomes at least 0.967. (3) End to end: a row is memorised if its
sure prefix is its whole target. The attempt on a memorised row gives the stored reference, and Lean accepts it.
(4) Cached decoding at the full length: generation uses a cache, and SFT uses a full pass. No token of a greedy attempt
of the screen adapter is more than the registered tolerance below the tokens that a full pass keeps. A known answer
that fails shows a fault between the policy and the verdict. The fitted adapters are diagnostic. No proving claim and
no RL run uses them.

Peak memory: references holds one tokenizer and one Lean process. fit as the SFT run of the student (7.99 GB of GPU
memory for Qwen and 10.8 GB for Ouro in job 2403). replay holds one row of at most 3072 tokens and its logits at the
target positions: about 3072 x 250,000 x 2 bytes = 1.5 GB for Qwen, and it converts 256 positions at a time. decode
holds one saved attempt of at most 8,600 tokens and the logits of 2048 positions: 2048 x 250,000 x 2 bytes = 1.0 GB
for Qwen. Its forward pass can also hold one attention matrix for each head of a layer: 8,600 x 8,600 x 2 bytes =
148 MB for each head. sample as the fresh TRAIN screen: one attempt of at most 8192 sampled tokens. Each row goes to
disk before the next row starts. Expected disk use: below 60 MB for each student.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

import fresh_train_screen as fts
import frozen_student_controls as fsc
from grader_pilot import read_rows, write_row
from whole_proof_sft import digest_file, save, seed_order

ADAPTERS = ("fitted", "screen")
DECODINGS = ("greedy", "sampled")
ARMS = (("greedy", "fitted"), ("sampled", "fitted"), ("greedy", "screen"))


def sub_panel(root, config):
    """The first theorems of each cell of the in-sample panel, in the order of the panel file."""
    path = root / config["controls_run"] / "cases.json"
    if digest_file(path) != config["panel_sha256"]:
        raise ValueError("The in-sample panel differs from the registered panel")
    cells = {}
    for case in json.loads(path.read_text())["cases"]:
        cells.setdefault((case["concept"], case["band"]), []).append(case)
    count = config["theorems_per_cell"]
    if any(len(members) < count for members in cells.values()):
        raise ValueError("A cell of the in-sample panel has too few theorems")
    return [case for members in cells.values() for case in members[:count]]


def sft_rows(root, config, model, cases):
    """The SFT row of each case, by theorem. Stop if the file or a proof differs from the registered one."""
    source = config["sft_rows"][model]
    if digest_file(root / source["path"]) != source["sha256"]:
        raise ValueError("The SFT rows of the student differ from the registered file")
    rows = {row["id"]: row for row in read_rows(root / source["path"])}
    chosen = {case["id"]: rows[case["id"]] for case in cases}
    if any(chosen[case["id"]]["proof_id"] != case["proof_id"] for case in cases):
        raise ValueError("An SFT row holds another proof than the reference of its case")
    return chosen


def sft_settings(protocol, model):
    """The optimizer settings of the SFT run that made the screen adapter of the student."""
    settings = {**protocol["whole_proof_sft"], **protocol["expanded_whole_proof_sft"]}
    return {**settings, **protocol["ouro_sft"]} if model == "ouro" else settings


def fit_rows(root, config, model, protocol):
    """The SFT rows of the sub-panel, in the one fixed order of the fit."""
    seed = sft_settings(protocol, model)["seed"] + 1
    rows = sft_rows(root, config, model, sub_panel(root, config)).values()
    return sorted(rows, key=lambda row: seed_order(seed, row["id"]))


def qwen_revision(root, protocol):
    """The pinned Qwen revision. Stop if it differs from the revision that the screen scored."""
    from grader_pilot import ACTOR

    revision = json.loads((root / "model-revisions.json").read_text())[ACTOR]
    receipt = root / protocol["fresh_train_screen"]["policy_receipts"] / "qwen/run-config.json"
    if revision != json.loads(receipt.read_text())["actor"]["actor_revision"]:
        raise ValueError("The pinned Qwen revision differs from the revision that the screen scored")
    return revision


def ouro_source(root):
    import torch
    from transformers import AutoTokenizer

    from ouro_dev import checkpoint

    source, receipt = checkpoint(root)
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tokenizer.padding_side = "left"
    return source, receipt, tokenizer


def student_tokenizer(root, model, protocol):
    if model == "ouro":
        return ouro_source(root)[2]
    from transformers import AutoTokenizer

    from grader_pilot import ACTOR

    return AutoTokenizer.from_pretrained(ACTOR, revision=qwen_revision(root, protocol), local_files_only=True)


def perfect_body(tokenizer, target, forced):
    """The Lean body that episode() takes from a generation that equals the SFT target of a row. episode() decodes
    the forced tokens and the tokens after them, and complete_body stops at the first closing fence."""
    from collect_progress import complete_body

    delimiter, = tokenizer.encode("</think>", add_special_tokens=False)
    cut = target.index(delimiter) + 1
    if target[cut:cut + len(forced)] != forced:
        raise ValueError("The forced fence tokens do not follow the reasoning delimiter of an SFT target")
    return complete_body("</think>" + tokenizer.decode(target[cut:], skip_special_tokens=False))


def references(root, run, model, protocol, config):
    """Give the body of each perfect generation to Lean, with the verifier settings of the screen."""
    import verify
    from grader_pilot import verified_candidate

    cases = sub_panel(root, config)
    trained = sft_rows(root, config, model, cases)
    tokenizer = student_tokenizer(root, model, protocol)
    forced = fsc.check_forced_tokens(root, config["sft_rows"][model], tokenizer,
                                     config["case_prefix"][model])["forced_token_ids"]
    out = run / model / "references"
    out.mkdir(parents=True)  # One writer for each reference file: a second run of the student stops here.
    with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
        for case in cases:
            body = perfect_body(tokenizer, trained[case["id"]]["target_tokens"], forced)
            result = {"id": case["id"], "band": case["band"], "concept": case["concept"],
                      "body_is_reference": fsc.body_digest(body) == case["reference_body_sha256"],
                      "verdict": verified_candidate(verifier, case["statement"], body)}
            write_row(out / "verdicts.jsonl", result)
            print(json.dumps({"reference_row": {**result, "verdict": result["verdict"]["status"]}}), flush=True)
    print(json.dumps({model: {"references": references_report(cases, read_rows(out / "verdicts.jsonl")),
                              "verdicts_sha256": digest_file(out / "verdicts.jsonl")}}), flush=True)


def fit(root, run, model, protocol, config):
    """Fit one adapter on the sub-panel rows. The model and the LoRA targets follow whole_proof_sft.train for Qwen
    and ouro_sft.fit_ouro for Ouro. The rows repeat in one fixed order, one time for each pass."""
    import torch

    from whole_proof_sft import fit_adapter

    settings = sft_settings(protocol, model)
    rows = fit_rows(root, config, model, protocol)
    if len(rows) % settings["grad_accum"]:
        raise ValueError("The fitted rows must fill whole gradient accumulation batches")
    out = run / model / "fit"
    out.mkdir(parents=True)  # One writer for each fitted adapter: a second fit of the student stops here.
    for row in rows:
        write_row(out / "sft-train.jsonl", row)
    receipt = {"sha256": digest_file(out / "sft-train.jsonl"), "rows": len(rows), "passes": config["passes"],
               "source_sha256": config["sft_rows"][model]["sha256"], "slurm_job": os.environ["SLURM_JOB_ID"]}
    save(out / "sft-input-receipt.json", receipt)
    save(out / "run-config.json", {"protocol": config, "sft_settings": settings, "model": model,
                                   "slurm_job": os.environ["SLURM_JOB_ID"]})
    schedule = rows * config["passes"]
    torch.manual_seed(settings["seed"])
    if model == "qwen":
        from transformers import Qwen3_5ForConditionalGeneration

        from grader_pilot import ACTOR

        revision = qwen_revision(root, protocol)
        network = Qwen3_5ForConditionalGeneration.from_pretrained(ACTOR, revision=revision, local_files_only=True,
                                                                  dtype=torch.bfloat16).to("cuda")
        targets = [name for name, module in network.named_modules() if isinstance(module, torch.nn.Linear)
                   and ".language_model.layers." in name
                   and name.rsplit(".", 1)[-1] in {"q_proj", "v_proj", "in_proj_qkv", "out_proj"}]
        fit_adapter(out, settings, revision, network, targets, schedule, receipt)
        return
    from ouro_dev import OuroGenerator

    source, weights, tokenizer = ouro_source(root)
    actor = OuroGenerator(source, tokenizer, settings["depth"])
    try:
        targets = [name for name, module in actor.model.named_modules() if isinstance(module, torch.nn.Linear)
                   and ".self_attn." in name and name.rsplit(".", 1)[-1] in {"q_proj", "v_proj"}]
        fit_adapter(out, settings, weights["revision"], actor.model, targets, schedule, receipt)
    finally:
        actor.close()


def load_fitted(root, run, model, protocol):
    """Load the fitted adapter as inference loads an adapter: from disk, on a new copy of the base model."""
    adapter = run / model / "fit/adapter"
    binding = {"model_family": model, "adapter_sha256": digest_file(adapter / "adapter_model.safetensors"),
               "sft_input_sha256": json.loads((run / model / "fit/sft-summary.json").read_text())["sft_input_sha256"]}
    if model == "qwen":
        from grader_pilot import ACTOR, Generator

        revision = qwen_revision(root, protocol)
        return {**binding, "actor_revision": revision}, Generator(ACTOR, revision, adapter=adapter)
    from ouro_dev import OuroGenerator

    source, weights, tokenizer = ouro_source(root)
    depth = protocol["ouro_sft"]["depth"]
    return ({**binding, "actor_revision": weights["revision"], "depth": depth, "dtype": "float32"},
            OuroGenerator(source, tokenizer, depth, adapter=adapter))


def load_adapter(root, run, model, adapter, protocol):
    if adapter == "screen":
        return fts.load_student(root, model, protocol, protocol["fresh_train_screen"])
    return load_fitted(root, run, model, protocol)


def replay_summary(target, top, logprob, floor):
    """Summarise the teacher-forced pass of one row. The sure prefix is the run of first target tokens that are the
    most probable token with at least the floor probability. The row is memorised if this run is the whole target."""
    sure = [want == got and math.exp(value) >= floor for want, got, value in zip(target, top, logprob, strict=True)]
    differences = [index for index, (want, got) in enumerate(zip(target, top)) if want != got]
    return {"target_tokens": len(target), "top1_equal": len(target) - len(differences),
            "first_difference": differences[0] if differences else None,
            "sure_prefix": sure.index(False) if False in sure else len(target),
            "mean_loss": -sum(logprob) / len(logprob), "lowest_target_probability": math.exp(min(logprob)),
            "memorised": all(sure)}


def forward_row(network, row, chunk=256):
    """One full forward pass over the prompt and the target of a row. For each target position: the most probable
    token and the log probability of the target token."""
    import torch

    prefix, target = row["prefix_tokens"], row["target_tokens"]
    ids = torch.tensor([prefix + target], dtype=torch.long, device="cuda")
    positions = torch.arange(len(prefix), len(prefix) + len(target), device="cuda")
    with torch.inference_mode():
        logits = network(input_ids=ids, logits_to_keep=positions - 1, use_cache=False).logits[0]
        goal = ids[0, positions]
        top, logprob = [], []
        for start in range(0, len(target), chunk):
            part = logits[start:start + chunk].float().log_softmax(dim=-1)
            top += part.argmax(dim=-1).tolist()
            logprob += part.gather(1, goal[start:start + chunk, None]).flatten().tolist()
    return top, logprob


def replay(root, run, model, adapter, protocol, config):
    rows = fit_rows(root, config, model, protocol)
    out = run / model / f"replay-{adapter}.jsonl"
    with out.open("x"):
        pass  # One writer for each replay file.
    binding, actor = load_adapter(root, run, model, adapter, protocol)
    try:
        for row in rows:
            top, logprob = forward_row(actor.model, row)
            result = {"id": row["id"], "band": row["band"], "concept": row["concept"],
                      **replay_summary(row["target_tokens"], top, logprob, config["memorised_probability_floor"])}
            write_row(out, result)
            print(json.dumps({"replay_row": {"adapter": adapter, **result}}), flush=True)
    finally:
        actor.close()
    print(json.dumps({model: {f"replay_{adapter}": {**replay_report(read_rows(out)),
                                                    "adapter_sha256": binding["adapter_sha256"],
                                                    "replay_sha256": digest_file(out)}}}), flush=True)


def arm_limits(protocol, decoding):
    """The sampling settings and the token caps of the fresh TRAIN screen. A greedy arm keeps one token at each step."""
    screen = protocol["fresh_train_screen"]
    return {**protocol["student_policy_rl"], "reasoning_tokens": screen["thinking_tokens"],
            "suffix_tokens": screen["proof_tokens"], **({"top_k": 1} if decoding == "greedy" else {})}


def arm_path(root, run, model, decoding, adapter, config):
    """The attempts file of an arm. The registered saved rows of the control run stand for the greedy arm of a screen
    adapter that has such rows."""
    source = config["screen_rows"].get(model) if (decoding, adapter) == ("greedy", "screen") else None
    if source is None:
        return run / model / f"{decoding}-{adapter}" / "attempts.jsonl"
    if digest_file(root / source["path"]) != source["sha256"]:
        raise ValueError(f"{model}: the saved screen-adapter attempts differ from the registered file")
    return root / source["path"]


def decode_summary(tokens, positions, supports, gaps, tolerance):
    """Compare the saved tokens of one attempt with the supports of a pass without cache. A token is outside if its
    support does not hold it, and far outside if it is more than the tolerance below its support. The control asks
    the same question with the support of the position before: a comparison of the right positions finds most of
    these tokens outside. by_thousand counts the tokens, the outside tokens and the far tokens of each 1000 sampled
    tokens."""
    steps = list(zip(tokens, positions, supports, gaps, strict=True))
    outside = [index for index, (token, _, support, _) in enumerate(steps) if token not in support]
    far = [index for index in outside if gaps[index] > tolerance]
    pairs = [index for index in range(1, len(steps)) if positions[index] == positions[index - 1] + 1]
    thousands = {}
    for name, members in (("tokens", range(len(steps))), ("outside", outside), ("far_outside", far)):
        for index in members:
            thousands.setdefault(str(index // 1000), Counter())[name] += 1
    return {"sampled_tokens": len(steps), "outside": len(outside), "first_outside": outside[0] if outside else None,
            "far_outside": len(far), "first_far_outside": far[0] if far else None,
            "largest_gap": max((gaps[index] for index in outside), default=0.0), "control_pairs": len(pairs),
            "control_outside": sum(tokens[index] not in supports[index - 1] for index in pairs),
            "by_thousand": thousands}


def support_gaps(logits, saved, limits):
    """For each row of logits: the tokens that the sampler of the screen keeps, and the distance of the saved token
    below the lowest kept token, in logits divided by the temperature. The protocol sets no first-token exclusion, so
    each position has the same sampler."""
    from student_policy_rl import TracedSampler

    scaled = logits.gather(1, saved[:, None]).flatten().float() / limits["temperature"]
    sampler = TracedSampler(limits)
    for index in range(len(saved)):
        sampler(saved[None, :1], logits[index:index + 1])
    return ([step["ids"] for step in sampler.steps],
            [min(step["logits"]) - value for step, value in zip(sampler.steps, scaled.tolist(), strict=True)])


def decode_row(network, row, limits, chunk=2048):
    """One full forward pass without cache over a saved attempt, for at most chunk sampled positions at a time. For
    each sampled position: the kept tokens and the distance of the saved token, as support_gaps gives them."""
    import torch

    device = next(network.parameters()).device
    ids = torch.tensor([row["sequence"]], dtype=torch.long, device=device)
    supports, gaps = [], []
    with torch.inference_mode():
        for start in range(0, len(row["sampled_positions"]), chunk):
            positions = torch.tensor(row["sampled_positions"][start:start + chunk], dtype=torch.long, device=device)
            logits = network(input_ids=ids, logits_to_keep=positions - 1, use_cache=False).logits[0]
            kept, distances = support_gaps(logits, ids[0, positions], limits)
            supports += kept
            gaps += distances
    return supports, gaps


def decode(root, run, model, adapter, decoding, protocol, config):
    """Compare the saved attempts of an arm with a pass without cache of the adapter that made them."""
    limits = arm_limits(protocol, decoding)
    rows = ordered_rows(arm_path(root, run, model, decoding, adapter, config), sub_panel(root, config),
                        config["seed"], f"{model} {decoding} {adapter}")
    out = run / model / f"decode-{decoding}-{adapter}.jsonl"
    with out.open("x"):
        pass  # One writer for each decode file.
    binding, actor = load_adapter(root, run, model, adapter, protocol)
    try:
        for row in rows:
            supports, gaps = decode_row(actor.model, row, limits)
            tokens = [row["sequence"][position] for position in row["sampled_positions"]]
            result = {"id": row["id"], **decode_summary(tokens, row["sampled_positions"], supports, gaps,
                                                         config["decode_gap_tolerance"])}
            write_row(out, result)
            print(json.dumps({"decode_row": {"adapter": adapter, "decoding": decoding, **result}}), flush=True)
    finally:
        actor.close()
    print(json.dumps({model: {f"decode_{decoding}_{adapter}": {**decode_report(read_rows(out), rows, config),
                                                               "adapter_sha256": binding["adapter_sha256"],
                                                               "decode_sha256": digest_file(out)}}}), flush=True)


def sample(root, run, model, adapter, decoding, protocol, config):
    import verify
    from student_policy_rl import episode

    prefix = config["case_prefix"][model]
    cases = [{**case, "prefix": prefix} for case in sub_panel(root, config)]
    greedy = decoding == "greedy"
    limits = arm_limits(protocol, decoding)
    binding, actor = load_adapter(root, run, model, adapter, protocol)
    try:
        fence = fsc.check_forced_tokens(root, config["sft_rows"][model], actor.tokenizer, prefix)
        out = run / model / f"{decoding}-{adapter}"
        out.mkdir(parents=True)
        save(out / "run-config.json", {"actor": binding, "slurm_job": os.environ["SLURM_JOB_ID"], "adapter": adapter,
                                       "decoding": decoding, "groups": len(cases), "seed": config["seed"],
                                       "separate_seeds": not greedy, "limits": limits, "fence_check": fence})
        with verify.Verifier(root / "cache/lean-runtime", out / "lean") as verifier:
            def draw(case, seed):
                return fsc.seeded_attempt(lambda item, stream: fsc.support_width(
                    episode(actor, verifier, item, stream, limits), greedy), case, seed, not greedy)

            summary = fsc.run_arm(out, f"{decoding}_{adapter}", "in_sample", cases, [config["seed"]], draw,
                                  log=lambda line: print(line, flush=True))
        print(json.dumps({model: {f"{decoding}_{adapter}": summary}}), flush=True)
    finally:
        actor.close()


def common_prefix(first, second):
    count = 0
    for one, two in zip(first, second):
        if one != two:
            break
        count += 1
    return count


def attempt_check(row, trained, reference_digest, replayed=None):
    """Compare one attempt with the SFT row of its theorem and, if given, with the replay of that row. A greedy
    attempt is as predicted if it leaves the target at the first position where the replay ranks another token first."""
    start = min(row["sampled_positions"])
    generated, target = row["sequence"][start:], trained["target_tokens"]
    shared = common_prefix(generated, target)
    check = {"id": row["id"], "status": row["verdict"]["status"], "proof_cap": bool(row["proof_cap_hit"]),
             "prompt_equal": row["sequence"][:start] == trained["prefix_tokens"],
             "target_tokens": len(target), "generated_tokens": len(generated), "common_prefix": shared,
             "reproduced": shared == len(target),
             "body_is_reference": fsc.body_digest(row["body"]) == reference_digest}
    if replayed is not None:
        first = replayed["first_difference"]
        check.update(sure_prefix=replayed["sure_prefix"], sure_prefix_kept=shared >= replayed["sure_prefix"],
                     memorised=replayed["memorised"], as_predicted=shared == (len(target) if first is None else first))
    return check


def known_answer(checks):
    """The known answers of the attempts with the fitted adapter. Each attempt starts with at least the sure prefix
    of its row. The attempt on a memorised row gives the stored reference, and Lean accepts it."""
    memorised = [check for check in checks if check["memorised"]]
    return {"rows": len(checks), "sure_prefix_tokens": sum(check["sure_prefix"] for check in checks),
            "sure_prefix_lost": sorted(check["id"] for check in checks if not check["sure_prefix_kept"]),
            "memorised_rows": len(memorised), "reproduced": sum(check["reproduced"] for check in memorised),
            "body_is_reference": sum(check["body_is_reference"] for check in memorised),
            "accepted": sum(check["status"] == "accepted" for check in memorised),
            "memorised_failed": sorted(check["id"] for check in memorised
                                       if not (check["body_is_reference"] and check["status"] == "accepted"))}


def label(reference, answers, minimum, decoded):
    """A failed known answer gives pipeline_fault. With no failure, the decode check must be sensitive, and the
    end-to-end answer needs enough memorised rows."""
    if (reference["failed"] or decoded["far_outside"]
            or any(answer["sure_prefix_lost"] or answer["memorised_failed"] for answer in answers)):
        return "pipeline_fault"
    if not decoded["sensitive"]:
        return "decode_check_not_sensitive"
    enough = min(answer["memorised_rows"] for answer in answers) >= minimum
    return "pipeline_sound" if enough else "too_few_memorised_rows"


def references_report(cases, rows):
    """The first known answer: the body of each perfect generation is the stored reference, and Lean accepts it."""
    if [row["id"] for row in rows] != [case["id"] for case in cases]:
        raise ValueError("The reference rows differ from the sub-panel")
    return {"rows": len(rows), "body_is_reference": sum(row["body_is_reference"] for row in rows),
            "verdicts": Counter(row["verdict"]["status"] for row in rows),
            "failed": sorted(row["id"] for row in rows
                             if not (row["body_is_reference"] and row["verdict"]["status"] == "accepted"))}


def replay_report(rows):
    """mean_loss weights each target token equally. mean_row_loss weights each row equally, as the step losses of the
    SFT log do."""
    tokens = sum(row["target_tokens"] for row in rows)
    return {"rows": len(rows), "memorised": sum(row["memorised"] for row in rows),
            "memorised_by_band": Counter(row["band"] for row in rows if row["memorised"]),
            "top1_equal": sum(row["top1_equal"] for row in rows), "target_tokens": tokens,
            "sure_prefix_tokens": sum(row["sure_prefix"] for row in rows),
            "mean_loss": sum(row["mean_loss"] * row["target_tokens"] for row in rows) / tokens,
            "mean_row_loss": sum(row["mean_loss"] for row in rows) / len(rows)}


def decode_report(rows, attempts, config):
    """The fourth known answer: no saved token is far outside the support of the pass without cache. The check is
    sensitive if its control finds at least the registered share of the control tokens outside."""
    if ([(row["id"], row["sampled_tokens"]) for row in rows]
            != [(attempt["id"], len(attempt["sampled_positions"])) for attempt in attempts]):
        raise ValueError("The decode rows differ from the attempts of the arm")
    keys = ("sampled_tokens", "outside", "far_outside", "control_pairs", "control_outside")
    total = {key: sum(row[key] for row in rows) for key in keys}
    thousands = {}
    for row in rows:
        for band, counts in row["by_thousand"].items():
            thousands.setdefault(band, Counter()).update(counts)
    share = total["control_outside"] / total["control_pairs"] if total["control_pairs"] else 0.0
    return {"rows": len(rows), **total,
            "rows_with_far_outside": sorted(row["id"] for row in rows if row["far_outside"]),
            "largest_gap": max((row["largest_gap"] for row in rows), default=0.0),
            "control_share": share, "sensitive": share >= config["decode_control_floor"],
            "by_thousand": {band: thousands[band] for band in sorted(thousands, key=int)}}


def attempts_report(cases, rows, trained, replayed, greedy):
    checks = [attempt_check(row, trained[row["id"]], case["reference_body_sha256"],
                            replayed[row["id"]] if replayed else None)
              for case, row in zip(cases, rows, strict=True)]
    bands = {}
    for case, check in zip(cases, checks, strict=True):
        entry = bands.setdefault(case["band"], Counter())
        entry["attempts"] += 1
        entry["accepted"] += check["status"] == "accepted"
        entry["reproduced"] += check["reproduced"]
    same = [check for check in checks if check["body_is_reference"]]
    report = {"attempts": len(checks), "verdicts": Counter(check["status"] for check in checks),
              "proof_caps": sum(check["proof_cap"] for check in checks),
              "prompt_equal": sum(check["prompt_equal"] for check in checks),
              "reproduced": sum(check["reproduced"] for check in checks),
              "body_is_reference": len(same),
              "reference_not_accepted": sum(check["status"] != "accepted" for check in same),
              "tokens_after_target": Counter(str(check["generated_tokens"] - check["target_tokens"])
                                             for check in checks if check["reproduced"]),
              "bands": bands}
    if replayed and greedy:
        report["not_as_predicted"] = sorted(check["id"] for check in checks if not check["as_predicted"])
    return report, checks


def ordered_rows(path, cases, seed, name):
    """The saved attempts of the cases, one for each case, in the order of the cases."""
    rows = {row["id"]: row for row in read_rows(path) if row["seed"] == seed}
    if any(case["id"] not in rows for case in cases):
        raise ValueError(f"{name}: an attempt of the sub-panel is missing")
    return [rows[case["id"]] for case in cases]


def pass_losses(records, steps):
    """The mean step loss of the first pass and of the last pass."""
    if not records or len(records) % steps:
        raise ValueError("The loss log does not hold whole passes")
    def mean(part):
        return sum(record["loss"] for record in part) / len(part)

    return {"passes": len(records) // steps, "first_pass_mean_loss": mean(records[:steps]),
            "last_pass_mean_loss": mean(records[-steps:])}


def student_report(root, run, model, cases, protocol, config):
    entry = {}
    if (run / model / "references/verdicts.jsonl").exists():
        entry["references"] = references_report(cases, read_rows(run / model / "references/verdicts.jsonl"))
    fitted = fit_rows(root, config, model, protocol)
    trained = {row["id"]: row for row in fitted}
    fit_run = run / model / "fit"
    if (fit_run / "sft-summary.json").exists():
        if [row["id"] for row in read_rows(fit_run / "sft-train.jsonl")] != [row["id"] for row in fitted]:
            raise ValueError(f"{model}: the fitted rows differ from the rows of the sub-panel")
        summary = json.loads((fit_run / "sft-summary.json").read_text())
        steps = len(trained) // sft_settings(protocol, model)["grad_accum"]
        entry["fit"] = {"rows": len(trained), "optimizer_steps": summary["optimizer_steps"],
                        "seconds": summary["seconds"], **pass_losses(read_rows(fit_run / "sft-loss.jsonl"), steps)}
    replays = {}
    for adapter in ADAPTERS:
        path = run / model / f"replay-{adapter}.jsonl"
        if path.exists():
            rows = read_rows(path)
            if [row["id"] for row in rows] != [row["id"] for row in fitted]:
                raise ValueError(f"{model}: the replay rows of the {adapter} adapter differ from the fitted rows")
            replays[adapter] = {row["id"]: row for row in rows}
            entry[f"replay_{adapter}"] = replay_report(rows)
    answers = {}
    for decoding, adapter in ARMS:
        path = arm_path(root, run, model, decoding, adapter, config)
        if not path.exists():
            continue
        rows = ordered_rows(path, cases, config["seed"], f"{model} {decoding} {adapter}")
        entry[f"{decoding}_{adapter}"], checks = attempts_report(cases, rows, trained, replays.get(adapter),
                                                                 decoding == "greedy")
        if adapter == "fitted" and "fitted" in replays:
            answers[decoding] = entry[f"known_answer_{decoding}"] = known_answer(checks)
        decoded = run / model / f"decode-{decoding}-{adapter}.jsonl"
        if decoded.exists():
            entry[f"decode_{decoding}_{adapter}"] = decode_report(read_rows(decoded), rows, config)
    if "references" in entry and len(answers) == len(DECODINGS) and "decode_greedy_screen" in entry:
        entry["label"] = label(entry["references"], list(answers.values()), config["minimum_memorised_rows"],
                               entry["decode_greedy_screen"])
    return entry


def recount(root, run, protocol, config):
    cases = sub_panel(root, config)
    report = {"sub_panel": {"groups": len(cases), "ids": [case["id"] for case in cases]}, "students": {}}
    for model in fts.MODELS:
        entry = student_report(root, run, model, cases, protocol, config)
        if entry:
            report["students"][model] = entry
    return report


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("references", "fit", "replay", "decode", "sample"):
        command = commands.add_parser(name)
        command.add_argument("model", choices=fts.MODELS)
        if name in ("replay", "decode", "sample"):
            command.add_argument("adapter", choices=ADAPTERS)
        if name in ("decode", "sample"):
            command.add_argument("decoding", choices=DECODINGS)
    commands.add_parser("recount")
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run inside a B200 allocation")
    root = Path.cwd()
    protocol = json.loads((Path(__file__).parent / "protocol.json").read_text())
    config = protocol["small_subset_overfit_check"]
    run = root / config["run"]
    if args.command == "recount":
        print(json.dumps(recount(root, run, protocol, config), ensure_ascii=False), flush=True)
    elif args.command == "fit":
        fit(root, run, args.model, protocol, config)
    elif args.command == "replay":
        replay(root, run, args.model, args.adapter, protocol, config)
    elif args.command == "decode":
        decode(root, run, args.model, args.adapter, args.decoding, protocol, config)
    else:
        import verify

        verify.HEADER += "set_option autoImplicit false\n"
        if args.command == "references":
            references(root, run, args.model, protocol, config)
        else:
            sample(root, run, args.model, args.adapter, args.decoding, protocol, config)


if __name__ == "__main__":
    main()
