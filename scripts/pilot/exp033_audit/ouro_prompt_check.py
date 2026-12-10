"""Compare the inference prompt of each student with the prompt of its SFT rows, token by token.

The saved screen rows give the inference prompt of fresh theorems. Split the decoded prompt tokens around the user
message to get the template, put the statement of each in-sample panel theorem into the template, encode it, and
compare the tokens with the prefix tokens of the SFT row of that theorem. Tokenizer only. No model."""
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

base = Path(sys.argv[1])
cases = {case["id"]: case for case in json.loads((base / "controls/cases.json").read_text())["cases"]}
sources = {"ouro": ("final/ouro-gcd/stage-a.jsonl", "sftrows/ouro-sft-train.jsonl", "tok/ouro/tokenizer.json"),
           "qwen": ("screen/qwen/gcd/stage-a.jsonl", "sftrows/qwen-sft-train.jsonl", "tok/qwen/tokenizer.json")}
for model, (screen, sft, tok) in sources.items():
    tokenizer = Tokenizer.from_file(str(base / tok))
    rows = [json.loads(line) for line in (base / screen).read_text().splitlines() if line.strip()]
    templates = set()
    for row in rows:
        start = min(row["sampled_positions"])
        text = tokenizer.decode(row["sequence"][:start], skip_special_tokens=False)
        assert text.count(row["prompt"]) == 1 and row["prompt"].count(row["statement"]) == 1
        head, tail = text.split(row["prompt"])
        before, after = row["prompt"].split(row["statement"])
        templates.add((head, before, after, tail))
        assert tokenizer.encode(text, add_special_tokens=False).ids == row["sequence"][:start]
    assert len(templates) == 1, len(templates)
    head, before, after, tail = templates.pop()
    trained = {}
    for line in (base / sft).read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            trained[item["id"]] = item
    equal, first_bad = 0, None
    for case_id, case in cases.items():
        expected = tokenizer.encode(head + before + case["statement"] + after + tail, add_special_tokens=False).ids
        same = expected == trained[case_id]["prefix_tokens"]
        equal += same
        if not same and first_bad is None:
            first_bad = (case_id, expected[:12], trained[case_id]["prefix_tokens"][:12],
                         expected[-12:], trained[case_id]["prefix_tokens"][-12:])
    print(json.dumps({"student": model, "screen_rows": len(rows), "sft_rows": len(trained), "panel_theorems": len(cases),
                      "sft_prompt_equals_inference_prompt": equal, "template_head": head, "template_tail": tail,
                      "first_difference": first_bad}, ensure_ascii=False))
