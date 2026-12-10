"""Run the tests against deliberately broken copies of overfit_check.py. Each broken copy must fail a test."""
import os
import pathlib
import subprocess
import sys
import tempfile

pilot = pathlib.Path(sys.argv[1])
source = (pilot / "overfit_check.py").read_text()
tests = (pilot / "test_overfit_check.py").read_text()
MUTATIONS = [
    # sub_panel
    ("members[:count]]", "members[-count:]]"),
    ('if digest_file(path) != config["panel_sha256"]:', 'if digest_file(path) == "x":'),
    ("if any(len(members) < count for members in cells.values()):", "if any(len(members) < 0 for members in cells.values()):"),
    # sft_rows
    ('    source = config["sft_rows"][model]\n    if digest_file(root / source["path"]) != source["sha256"]:',
     '    source = config["sft_rows"][model]\n    if False:'),
    ('    source = config["sft_rows"][model]\n    if digest_file', '    source = config["sft_rows"]["qwen"]\n    if digest_file'),
    ('if any(chosen[case["id"]]["proof_id"] != case["proof_id"] for case in cases):', 'if False:'),
    # sft_settings, qwen_revision, student_tokenizer
    ('return {**settings, **protocol["ouro_sft"]} if model == "ouro" else settings', 'return {**settings, **protocol["ouro_sft"]} if model == "qwen" else settings'),
    ('if revision != json.loads(receipt.read_text())["actor"]["actor_revision"]:', 'if False:'),
    ('    if model == "ouro":\n        return ouro_source(root)[2]', '    if model == "qwen":\n        return ouro_source(root)[2]'),
    ('revision=qwen_revision(root, protocol), local_files_only=True)', 'revision=None, local_files_only=True)'),
    # perfect_body
    ('    if target[cut:cut + len(forced)] != forced:', '    if False:'),
    ('    cut = target.index(delimiter) + 1\n    if target', '    cut = target.index(delimiter)\n    if target'),
    ('tokenizer.decode(target[cut:], skip_special_tokens=False)', 'tokenizer.decode(target[cut:], skip_special_tokens=True)'),
    # references
    ('"body_is_reference": fsc.body_digest(body) == case["reference_body_sha256"],', '"body_is_reference": True,'),
    ('                                     config["case_prefix"][model])["forced_token_ids"]', '                                     "")["forced_token_ids"]'),
    ('"verdict": verified_candidate(verifier, case["statement"], body)}', '"verdict": verified_candidate(verifier, case["statement"], "")}'),
    ('    out = run / model / "references"\n    out.mkdir(parents=True)', '    out = run / model / "references"\n    out.mkdir(parents=True, exist_ok=True)'),
    ('            body = perfect_body(tokenizer, trained[case["id"]]["target_tokens"], forced)',
     '            body = perfect_body(tokenizer, trained[cases[0]["id"]]["target_tokens"], forced)'),
    # fit
    ('    seed = sft_settings(protocol, model)["seed"] + 1', '    seed = sft_settings(protocol, model)["seed"]'),
    ('schedule = rows * config["passes"]', 'schedule = rows'),
    ('if len(rows) % settings["grad_accum"]:', 'if len(rows) % 3:'),
    # load_adapter
    ('    if adapter == "screen":\n        return fts.load_student(', '    if adapter == "fitted":\n        return fts.load_student('),
    ('return fts.load_student(root, model, protocol, protocol["fresh_train_screen"])', 'return fts.load_student(root, model, protocol, protocol["student_policy_rl"])'),
    # replay_summary
    ('sure = [want == got and math.exp(value) >= floor for', 'sure = [math.exp(value) >= floor for'),
    ('sure = [want == got and math.exp(value) >= floor for', 'sure = [want == got for'),
    ('"first_difference": differences[0] if differences else None', '"first_difference": differences[-1] if differences else None'),
    ('"sure_prefix": sure.index(False) if False in sure else len(target),', '"sure_prefix": sure.count(True),'),
    ('"memorised": all(sure)}', '"memorised": any(sure)}'),
    ('"top1_equal": len(target) - len(differences),', '"top1_equal": len(target),'),
    # replay
    ('    out = run / model / f"replay-{adapter}.jsonl"', '    out = run / model / "replay.jsonl"'),
    ('    rows = fit_rows(root, config, model, protocol)\n    out = run / model / f"replay-', '    rows = fit_rows(root, config, model, protocol)[:-1]\n    out = run / model / f"replay-'),
    ('**replay_summary(row["target_tokens"], top, logprob, config["memorised_probability_floor"])}', '**replay_summary(row["target_tokens"], top, logprob, 0.0)}'),
    ('    binding, actor = load_adapter(root, run, model, adapter, protocol)\n    try:\n        for row in rows:\n            top, logprob',
     '    binding, actor = load_adapter(root, run, model, "fitted", protocol)\n    try:\n        for row in rows:\n            top, logprob'),
    # sample
    ('**({"top_k": 1} if decoding == "greedy" else {})}', '**({"top_k": 2} if decoding == "greedy" else {})}'),
    ('**({"top_k": 1} if decoding == "greedy" else {})}', '**({"top_k": 1} if decoding == "sampled" else {})}'),
    ('"suffix_tokens": screen["proof_tokens"], **(', '"suffix_tokens": 768, **('),
    ('    prefix = config["case_prefix"][model]\n    cases = [{**case, "prefix": prefix}', '    prefix = ""\n    cases = [{**case, "prefix": prefix}'),
    ('    greedy = decoding == "greedy"\n', '    greedy = True\n'),
    ('    greedy = decoding == "greedy"\n', '    greedy = False\n'),
    ('episode(actor, verifier, item, stream, limits), greedy), case, seed, not greedy)', 'episode(actor, verifier, item, stream, limits), True), case, seed, not greedy)'),
    ('episode(actor, verifier, item, stream, limits), greedy), case, seed, not greedy)', 'episode(actor, verifier, item, stream, limits), greedy), case, seed, False)'),
    ('episode(actor, verifier, item, stream, limits), greedy), case, seed, not greedy)', 'episode(actor, verifier, item, stream, limits), greedy), case, seed, True)'),
    ('"in_sample", cases, [config["seed"]], draw,', '"in_sample", cases, [config["seed"] + 14], draw,'),
    ('        out = run / model / f"{decoding}-{adapter}"', '        out = run / model / f"greedy-{adapter}"'),
    ('    binding, actor = load_adapter(root, run, model, adapter, protocol)\n    try:\n        fence =',
     '    binding, actor = load_adapter(root, run, model, "fitted", protocol)\n    try:\n        fence ='),
    # decode_summary
    ('enumerate(steps) if token not in support]', 'enumerate(steps) if token in support]'),
    ('    far = [index for index in outside if gaps[index] > tolerance]', '    far = [index for index in outside if gaps[index] >= tolerance]'),
    ('    far = [index for index in outside if gaps[index] > tolerance]', '    far = [index for index in range(len(steps)) if gaps[index] > tolerance]'),
    ('if positions[index] == positions[index - 1] + 1]', 'if True]'),
    ('"largest_gap": max((gaps[index] for index in outside), default=0.0), "control_pairs"', '"largest_gap": max(gaps, default=0.0), "control_pairs"'),
    ('sum(tokens[index] not in supports[index - 1] for index in pairs)', 'sum(tokens[index] not in supports[index] for index in pairs)'),
    ('thousands.setdefault(str(index // 1000), Counter())[name] += 1', 'thousands.setdefault(str(index // 100), Counter())[name] += 1'),
    ('"first_outside": outside[0] if outside else None', '"first_outside": outside[-1] if outside else None'),
    ('"first_far_outside": far[0] if far else None', '"first_far_outside": far[-1] if far else None'),
    ('    steps = list(zip(tokens, positions, supports, gaps, strict=True))', '    steps = list(zip(tokens, positions, supports, gaps))'),
    ('"control_pairs": len(pairs),', '"control_pairs": len(steps),'),
    # support_gaps, decode_row
    ('    scaled = logits.gather(1, saved[:, None]).flatten().float() / limits["temperature"]', '    scaled = logits.gather(1, saved[:, None]).flatten().float()'),
    ('        sampler(saved[None, :1], logits[index:index + 1])', '        sampler(saved[None, :1], logits[0:1])'),
    ('[min(step["logits"]) - value for step, value in', '[max(step["logits"]) - value for step, value in'),
    ('logits = network(input_ids=ids, logits_to_keep=positions - 1, use_cache=False).logits[0]\n            kept', 'logits = network(input_ids=ids, logits_to_keep=positions, use_cache=False).logits[0]\n            kept'),
    ('            kept, distances = support_gaps(logits, ids[0, positions], limits)', '            kept, distances = support_gaps(logits, ids[0, positions - 1], limits)'),
    ('            supports += kept\n', '            supports = kept\n'),
    # decode
    ('    limits = arm_limits(protocol, decoding)\n    rows = ordered_rows(', '    limits = arm_limits(protocol, "sampled")\n    rows = ordered_rows('),
    ('    out = run / model / f"decode-{decoding}-{adapter}.jsonl"\n    with out.open("x"):', '    out = run / model / "decode.jsonl"\n    with out.open("x"):'),
    ('    out = run / model / f"decode-{decoding}-{adapter}.jsonl"\n    with out.open("x"):', '    out = run / model / f"decode-{decoding}-{adapter}.jsonl"\n    with out.open("w"):'),
    ('    binding, actor = load_adapter(root, run, model, adapter, protocol)\n    try:\n        for row in rows:\n            supports, gaps',
     '    binding, actor = load_adapter(root, run, model, "fitted", protocol)\n    try:\n        for row in rows:\n            supports, gaps'),
    ('            tokens = [row["sequence"][position] for position in row["sampled_positions"]]', '            tokens = [row["sequence"][position - 1] for position in row["sampled_positions"]]'),
    ('                                                         config["decode_gap_tolerance"])}', '                                                         0.0)}'),
    ('    rows = ordered_rows(arm_path(root, run, model, decoding, adapter, config), sub_panel(root, config),', '    rows = ordered_rows(arm_path(root, run, model, "sampled", adapter, config), sub_panel(root, config),'),
    # decode_report
    ('            != [(attempt["id"], len(attempt["sampled_positions"])) for attempt in attempts]):', '            != [(row["id"], row["sampled_tokens"]) for row in rows]):'),
    ('    if ([(row["id"], row["sampled_tokens"]) for row in rows]', '    if ([(row["id"], 0) for row in rows]'),
    ('"sensitive": share >= config["decode_control_floor"],', '"sensitive": share > config["decode_control_floor"],'),
    ('share = total["control_outside"] / total["control_pairs"] if total["control_pairs"] else 0.0', 'share = total["control_outside"] / total["control_pairs"]'),
    ('share = total["control_outside"] / total["control_pairs"] if total["control_pairs"] else 0.0', 'share = total["outside"] / total["sampled_tokens"] if total["control_pairs"] else 0.0'),
    ('sorted(row["id"] for row in rows if row["far_outside"]),', 'sorted(row["id"] for row in rows if row["outside"]),'),
    ('for band in sorted(thousands, key=int)}', 'for band in sorted(thousands)}'),
    ('"largest_gap": max((row["largest_gap"] for row in rows), default=0.0),', '"largest_gap": min((row["largest_gap"] for row in rows), default=0.0),'),
    ('            thousands.setdefault(band, Counter()).update(counts)', '            thousands.setdefault(band, Counter(counts))'),
    # common_prefix, attempt_check
    ("        if one != two:\n            break\n", "        if one != two:\n            continue\n"),
    ('"reproduced": shared == len(target),', '"reproduced": shared >= len(target) - 1,'),
    ('"prompt_equal": row["sequence"][:start] == trained["prefix_tokens"],', '"prompt_equal": True,'),
    ('"body_is_reference": fsc.body_digest(row["body"]) == reference_digest}', '"body_is_reference": True}'),
    ('sure_prefix_kept=shared >= replayed["sure_prefix"],', 'sure_prefix_kept=shared > replayed["sure_prefix"],'),
    ('sure_prefix_kept=shared >= replayed["sure_prefix"],', 'sure_prefix_kept=True,'),
    ('as_predicted=shared == (len(target) if first is None else first))', 'as_predicted=True)'),
    ('as_predicted=shared == (len(target) if first is None else first))', 'as_predicted=shared == (first or len(target)))'),
    ('memorised=replayed["memorised"], as_predicted', 'memorised=True, as_predicted'),
    # known_answer
    ('    memorised = [check for check in checks if check["memorised"]]', '    memorised = list(checks)'),
    ('if not check["sure_prefix_kept"]),', 'if check["sure_prefix_kept"]),'),
    ('if not (check["body_is_reference"] and check["status"] == "accepted"))}', 'if not check["body_is_reference"])}'),
    ('if not (check["body_is_reference"] and check["status"] == "accepted"))}', 'if not check["status"] == "accepted")}'),
    ('"sure_prefix_tokens": sum(check["sure_prefix"] for check in checks),', '"sure_prefix_tokens": sum(check["sure_prefix"] for check in memorised),'),
    ('"accepted": sum(check["status"] == "accepted" for check in memorised),', '"accepted": sum(check["status"] == "accepted" for check in checks),'),
    # label
    ('    if (reference["failed"] or decoded["far_outside"]', '    if (decoded["far_outside"]'),
    ('    if (reference["failed"] or decoded["far_outside"]', '    if (reference["failed"]'),
    ('    if not decoded["sensitive"]:', '    if False:'),
    ('    if not decoded["sensitive"]:', '    if decoded["sensitive"]:'),
    ('any(answer["sure_prefix_lost"] or answer["memorised_failed"] for answer in answers)', 'any(answer["sure_prefix_lost"] for answer in answers)'),
    ('any(answer["sure_prefix_lost"] or answer["memorised_failed"] for answer in answers)', 'any(answer["memorised_failed"] for answer in answers)'),
    ('enough = min(answer["memorised_rows"] for answer in answers) >= minimum', 'enough = max(answer["memorised_rows"] for answer in answers) >= minimum'),
    ('enough = min(answer["memorised_rows"] for answer in answers) >= minimum', 'enough = min(answer["memorised_rows"] for answer in answers) > minimum'),
    ('return "pipeline_sound" if enough else "too_few_memorised_rows"', 'return "too_few_memorised_rows" if enough else "pipeline_sound"'),
    # references_report, replay_report
    ('    if [row["id"] for row in rows] != [case["id"] for case in cases]:', '    if False:'),
    ('if not (row["body_is_reference"] and row["verdict"]["status"] == "accepted"))}', 'if not row["body_is_reference"])}'),
    ('if not (row["body_is_reference"] and row["verdict"]["status"] == "accepted"))}', 'if not row["verdict"]["status"] == "accepted")}'),
    ('"mean_loss": sum(row["mean_loss"] * row["target_tokens"] for row in rows) / tokens,', '"mean_loss": sum(row["mean_loss"] for row in rows) / len(rows),'),
    ('"mean_row_loss": sum(row["mean_loss"] for row in rows) / len(rows)}', '"mean_row_loss": sum(row["mean_loss"] * row["target_tokens"] for row in rows) / tokens}'),
    ('"memorised_by_band": Counter(row["band"] for row in rows if row["memorised"]),', '"memorised_by_band": Counter(row["band"] for row in rows),'),
    ('"sure_prefix_tokens": sum(row["sure_prefix"] for row in rows),', '"sure_prefix_tokens": sum(row["top1_equal"] for row in rows),'),
    # attempts_report
    ('                            replayed[row["id"]] if replayed else None)', '                            None)'),
    ('entry["accepted"] += check["status"] == "accepted"', 'entry["accepted"] += 1'),
    ('entry["reproduced"] += check["reproduced"]', 'entry["reproduced"] += 1'),
    ('"proof_caps": sum(check["proof_cap"] for check in checks),', '"proof_caps": len(checks),'),
    ('"prompt_equal": sum(check["prompt_equal"] for check in checks),', '"prompt_equal": 0,'),
    ('for check in checks if check["reproduced"]),', 'for check in checks),'),
    ('"reference_not_accepted": sum(check["status"] != "accepted" for check in same),', '"reference_not_accepted": sum(check["status"] == "accepted" for check in same),'),
    ('    if replayed and greedy:', '    if replayed:'),
    ('    if replayed and greedy:', '    if greedy:'),
    ('for check in checks if not check["as_predicted"])', 'for check in checks if check["as_predicted"])'),
    # ordered_rows, pass_losses
    ('rows = {row["id"]: row for row in read_rows(path) if row["seed"] == seed}', 'rows = {row["id"]: row for row in read_rows(path)}'),
    ('if any(case["id"] not in rows for case in cases):', 'if False:'),
    ('"last_pass_mean_loss": mean(records[-steps:])}', '"last_pass_mean_loss": mean(records[:steps])}'),
    ("if not records or len(records) % steps:", "if not records:"),
    ("if not records or len(records) % steps:", "if len(records) % steps:"),
    # student_report, recount
    ('        if [row["id"] for row in read_rows(fit_run / "sft-train.jsonl")] != [row["id"] for row in fitted]:', '        if False:'),
    ('    if (fit_run / "sft-summary.json").exists():\n        if [row', '    if True:\n        if [row'),
    ('            if [row["id"] for row in rows] != [row["id"] for row in fitted]:', '            if False:'),
    ('steps = len(trained) // sft_settings(protocol, model)["grad_accum"]', 'steps = len(trained)'),
    ('if (decoding, adapter) == ("greedy", "screen") else None', 'if adapter == "screen" else None'),
    ('if (decoding, adapter) == ("greedy", "screen") else None', 'if (decoding, adapter) == ("greedy", "fitted") else None'),
    ('    if digest_file(root / source["path"]) != source["sha256"]:\n        raise ValueError(f"{model}: the saved', '    if False:\n        raise ValueError(f"{model}: the saved'),
    ('        return run / model / f"{decoding}-{adapter}" / "attempts.jsonl"', '        return run / model / f"greedy-{adapter}" / "attempts.jsonl"'),
    ('    if source is None:\n', '    if True:\n'),
    ('        if adapter == "fitted" and "fitted" in replays:', '        if adapter == "screen" and "screen" in replays:'),
    ('    if "references" in entry and len(answers) == len(DECODINGS) and "decode_greedy_screen" in entry:', '    if "references" in entry and answers and "decode_greedy_screen" in entry:'),
    ('    if "references" in entry and len(answers) == len(DECODINGS) and "decode_greedy_screen" in entry:', '    if len(answers) == len(DECODINGS) and "decode_greedy_screen" in entry:'),
    ('                               entry["decode_greedy_screen"])', '                               {"far_outside": 0, "sensitive": True})'),
    ('        decoded = run / model / f"decode-{decoding}-{adapter}.jsonl"', '        decoded = run / model / f"decode-{decoding}.jsonl"'),
    ('            entry[f"decode_{decoding}_{adapter}"] = decode_report(read_rows(decoded), rows, config)', '            entry[f"decode_{decoding}_{adapter}"] = decode_report(read_rows(decoded), read_rows(decoded), config)'),
    ('trained, replays.get(adapter),', 'trained, replays.get("fitted"),'),
    ('                                                                 decoding == "greedy")', '                                                                 True)'),
    ('        if entry:\n            report["students"][model] = entry', '        if True:\n            report["students"][model] = entry'),
    # main
    ('        if name in ("replay", "decode", "sample"):', '        if name in ("decode", "sample"):'),
    ('        if name in ("replay", "decode", "sample"):', '        if name in ("replay", "sample"):'),
    ('        if name in ("replay", "decode", "sample"):', '        if name in ("replay", "decode"):'),
    ('        if name in ("decode", "sample"):\n            command.add_argument("decoding"', '        if name in ("sample",):\n            command.add_argument("decoding"'),
    ('        if name in ("decode", "sample"):\n            command.add_argument("decoding"', '        if name in ("decode",):\n            command.add_argument("decoding"'),
    ('        decode(root, run, args.model, args.adapter, args.decoding, protocol, config)', '        decode(root, run, args.model, args.adapter, "greedy", protocol, config)'),
    ('        decode(root, run, args.model, args.adapter, args.decoding, protocol, config)', '        decode(root, run, args.model, "screen", args.decoding, protocol, config)'),
    ('    elif args.command == "decode":', '    elif args.command == "nothing":'),
    ('    if not os.environ.get("SLURM_JOB_ID"):\n        raise RuntimeError("Run inside a B200 allocation")\n    root = Path.cwd()', '    root = Path.cwd()'),
    ('        replay(root, run, args.model, args.adapter, protocol, config)', '        replay(root, run, args.model, "fitted", protocol, config)'),
    ('            sample(root, run, args.model, args.adapter, args.decoding, protocol, config)', '            sample(root, run, args.model, args.adapter, "greedy", protocol, config)'),
    ('        decode(root, run, args.model, args.adapter, args.decoding, protocol, config)', '        decode(root, run, args.model, "fitted", args.decoding, protocol, config)'),
    ('        decode(root, run, args.model, args.adapter, args.decoding, protocol, config)', '        decode(root, run, args.model, args.adapter, "greedy", protocol, config)'),
    ('        decode(root, run, args.model, args.adapter, args.decoding, protocol, config)', '        decode(root, run, args.model, args.adapter, "sampled", protocol, config)'),
    ('        decode(root, run, args.model, args.adapter, args.decoding, protocol, config)', '        decode(root, run, "qwen", args.adapter, args.decoding, protocol, config)'),
    ('        verify.HEADER += "set_option autoImplicit false\\n"', '        pass'),
    ('        if args.command == "references":\n            references(', '        if args.command != "references":\n            references('),
    ('    config = protocol["small_subset_overfit_check"]\n    run = root / config["run"]', '    config = protocol["small_subset_overfit_check"]\n    run = root / args.command'),
]
killed, survivors, absent = 0, [], []
for index, (old, new) in enumerate(MUTATIONS):
    if source.count(old) != 1:
        absent.append((index, old[:70]))
        continue
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        (folder / "overfit_check.py").write_text(source.replace(old, new))
        (folder / "protocol.json").write_text((pilot / "protocol.json").read_text())
        (folder / "test_overfit_check.py").write_text(tests)
        env = {**os.environ, "PYTHONPATH": str(pilot), "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", str(folder / "test_overfit_check.py")],
                                capture_output=True, text=True, env=env, cwd=folder)
        if result.returncode == 0:
            survivors.append((index, old[:80], new[:60]))
        else:
            killed += 1
print("mutations in the list:", len(MUTATIONS))
print("broken copies that fail a test:", killed, "of", killed + len(survivors))
for item in survivors:
    print("SURVIVOR:", item)
for item in absent:
    print("NOT APPLIED (text not found one time):", item)
