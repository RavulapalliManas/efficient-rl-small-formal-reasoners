#!/usr/bin/env python3
"""Restore source context for the unscored IDs in a completed TEST run."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

REVISIONS = {"formalmath": "8eea2550", "proverbench": "3b9f0670", "putnambench": "a635813f"}
ALLOWED_HEADER = re.compile(r"^(?:open\s|(?:noncomputable\s+)?(?:def|abbrev)\s|variable\s|\|)")
UNSAFE_HEADER = re.compile(
    r"\b(?:sorry|admit|axiom|unsafe|run_tac|run_cmd|elab|macro|set_option|native_decide|extern|implemented_by)\b"
    r"|(?m:^\s*#)"
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_sources(formalmath, proverbench, putnambench):
    sources = defaultdict(list)
    for row in json.loads(formalmath.read_text()):
        sources["formalmath", row["theorem_names"]].append(row["autoformalization"])
    for row in read_jsonl(proverbench):
        sources["proverbench", row["name"]].append(row["header"] + "\n" + row["formal_statement"])
    with tarfile.open(putnambench) as archive:
        for member in archive:
            path = Path(member.name)
            if "/lean4/src/" in member.name and path.suffix == ".lean" and member.isfile():
                with archive.extractfile(member) as stream:
                    sources["putnambench", path.stem].append(stream.read().decode())
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "original", "formalmath", "proverbench", "putnambench", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "scripts/data"))
    from audit_sft_corpus import bare_statement, preamble

    panel_path = args.original / "panel.json"
    panel = json.loads(panel_path.read_text())
    summary = json.loads((args.original / "summary.json").read_text())
    pool_path = args.repo / "data/exp031_splits_v4/test_pool.jsonl"
    if panel["source_sha256"]["pool"] != sha256(pool_path):
        raise SystemExit("The original panel used a different test pool")
    pool = {row["id"]: row for row in read_jsonl(pool_path)}
    sources = read_sources(args.formalmath, args.proverbench, args.putnambench)
    unscored = {item["problem_id"] for item in summary["root_rejections"]}
    rows = {item["problem_id"]: item for item in panel["rows"]}
    if not unscored <= rows.keys():
        raise SystemExit("The summary contains setup failures outside the original panel")

    contexts, excluded = {}, {}
    for problem in sorted(unscored):
        item = rows[problem]
        version = next(v for v in pool[problem]["versions"] if v["rid"] == item["statement_id"])
        candidates = {}
        for member in version["members"]:
            for raw in sources.get((member["source"], member["name"]), ()):
                if bare_statement(raw) == item["statement"]:
                    candidates.setdefault(preamble(raw), member)
        if len(candidates) != 1:
            excluded[problem] = "source contexts disagree or exact statement unavailable"
            continue
        (prefix, solo), member = next(iter(candidates.items()))
        match = UNSAFE_HEADER.search(prefix)
        if match:
            excluded[problem] = f"source context contains {match.group()}"
            continue
        if any(line.strip() and not line[0].isspace() and not ALLOWED_HEADER.match(line)
               for line in prefix.splitlines()):
            excluded[problem] = "unsupported context command"
            continue
        if not solo:
            # The old screen used scope-limited opens. The evaluator creates a
            # per-problem environment, so these opens stay local to this problem.
            prefix = "".join(line.removesuffix(" in") + "\n" for line in prefix.splitlines())
        contexts[problem] = {"prefix": prefix, "source": member["source"], "name": member["name"]}

    plan = {
        "original_panel_sha256": sha256(panel_path),
        "sources": {name: {"revision": revision, "sha256": sha256(getattr(args, name))}
                    for name, revision in REVISIONS.items()},
        "contexts": contexts,
        "excluded": excluded,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"scheduled": len(contexts), "excluded": Counter(excluded.values())}))


if __name__ == "__main__":
    main()
