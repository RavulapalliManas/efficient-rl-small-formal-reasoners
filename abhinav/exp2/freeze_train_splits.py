#!/usr/bin/env python3
"""Freeze deterministic, TRAIN-only approximate theorem-family holdouts.

The script reads pinned EXP-031 TRAIN and published DEV/test only to audit
leakage. It emits 400 whole-family problems plus 64 individual problems from
families that remain represented in candidate TRAIN. Family inference is
heuristic; see manifest method/limitations. No proofs are emitted.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

SEED = 310031
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9'.]*|[0-9]+|[^\s]", re.UNICODE)
DECL_RE = re.compile(r"\b(?:theorem|lemma|fact|example)\s+([A-Za-z_][A-Za-z_0-9'.]*)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path: Path) -> Iterator[dict[str, Any]]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{n}: expected JSON object")
                yield obj


def normalized_text(s: str) -> str:
    return " ".join(TOKEN_RE.findall(s))


def family_inputs(row: dict[str, Any]) -> tuple[set[str], str, str]:
    rid = row.get("id")
    if not isinstance(rid, str) or not rid:
        raise ValueError("TRAIN row missing string id")
    aliases = {rid}
    for key in ("merged_ids", "source_ids", "aliases"):
        values = row.get(key) or []
        if isinstance(values, list):
            aliases.update(x for x in values if isinstance(x, str) and x)
    stmt = row.get("statement")
    if not isinstance(stmt, str):
        raise ValueError(f"TRAIN row {rid} missing string statement")
    norm = normalized_text(stmt)
    name_keys = set()
    for item in row.get("proofs", []):
        names = DECL_RE.findall(item.get("proof", "").split(":= by", 1)[0])
        for name in names[:1]:
            if len(name) >= 12 and not re.fullmatch(r"(?:theorem|lemma|thm|example|foo|test)_?\d*", name, re.I):
                name_keys.add("decl:" + name)
    return aliases, norm, "\n".join(sorted(name_keys))


class DSU:
    def __init__(self, n: int): self.p = list(range(n))
    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b: self.p[max(a, b)] = min(a, b)


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="new output directory")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--family-problems", type=int, default=400)
    ap.add_argument("--unseen-problems", type=int, default=64)
    args = ap.parse_args()
    if args.output.exists(): raise SystemExit(f"refusing existing output directory: {args.output}")

    data = list(rows(args.train))
    ids, aliases, norms, keys = [], [], [], []
    seen = set()
    for row in data:
        a, norm, name = family_inputs(row)
        rid = row["id"]
        if rid in seen: raise ValueError(f"duplicate TRAIN id {rid}")
        seen.add(rid); ids.append(rid); aliases.append(a); norms.append(norm); keys.append(name)
    n = len(ids); dsu = DSU(n)
    # Canonical/source-ID alias linkage, exact normalized statement linkage,
    # explicit specific source proof declaration name linkage.
    alias_owner: dict[str, int] = {}; norm_owner: dict[str, int] = {}; name_owner: dict[str, int] = {}
    for i in range(n):
        for alias in aliases[i]:
            if alias in alias_owner: dsu.union(i, alias_owner[alias])
            else: alias_owner[alias] = i
        if norms[i]:
            if norms[i] in norm_owner: dsu.union(i, norm_owner[norms[i]])
            else: norm_owner[norms[i]] = i
        for name in keys[i].splitlines():
            if name in name_owner: dsu.union(i, name_owner[name])
            else: name_owner[name] = i
    # Approximate statement similarity with token 3-shingle blocking. Exclude
    # extremely common shingles to avoid broad, source-wide cliques.
    shingles: list[set[str]] = []
    posting: dict[str, list[int]] = defaultdict(list)
    for i, norm in enumerate(norms):
        toks = norm.split()
        sh = {" ".join(toks[j:j+3]) for j in range(max(1, len(toks)-2))} if toks else set()
        shingles.append(sh)
        for x in sh: posting[x].append(i)
    candidates: set[tuple[int, int]] = set()
    for members in posting.values():
        if len(members) <= 40:
            for q, a in enumerate(members):
                for b in members[q+1:]: candidates.add((a, b) if a < b else (b, a))
    for a, b in sorted(candidates):
        if jaccard(shingles[a], shingles[b]) >= 0.82:
            dsu.union(a, b)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n): groups[dsu.find(i)].append(i)
    fams = [sorted(v, key=lambda i: ids[i]) for v in groups.values()]
    fams.sort(key=lambda g: ids[g[0]])

    def read_ids(path):
        exact, alias_set, text_set = set(), set(), set()
        for row in rows(path):
            rid = row.get("id")
            if isinstance(rid, str):
                exact.add(rid)
            for key in ("merged_ids", "source_ids", "aliases"):
                alias_set.update(v for v in (row.get(key) or []) if isinstance(v, str))
            variants = [row] + row.get("versions", [])
            for version in variants:
                rid = version.get("rid")
                if isinstance(rid, str):
                    alias_set.add(rid)
                stmt = version.get("statement")
                if isinstance(stmt, str):
                    text_set.add(normalized_text(stmt))
        return exact, alias_set, text_set

    dev = read_ids(args.dev)
    test = read_ids(args.test)
    protected_ids = dev[0] | test[0]
    protected_alias = dev[1] | test[1]
    protected_text = dev[2] | test[2]
    overlaps = {
        "exact_ids": {i for i in range(n) if ids[i] in protected_ids},
        "aliases": {i for i in range(n) if aliases[i] & (protected_ids | protected_alias)},
        "normalized_statements": {i for i in range(n) if norms[i] in protected_text},
    }
    overlaps_any = set().union(*overlaps.values())
    quarantined_families = {k for k, family in enumerate(fams) if overlaps_any.intersection(family)}
    quarantine = {i for k in quarantined_families for i in fams[k]}

    rng = random.Random(args.seed)
    # Exact-size subset sum over family sizes. Tie-breaking is seeded and saved.
    eligible = [k for k, g in enumerate(fams) if k not in quarantined_families and len(g) <= args.family_problems]
    rng.shuffle(eligible)
    reachable: dict[int, tuple[int, int] | None] = {0: None}
    for k in eligible:
        size = len(fams[k])
        for total in sorted(list(reachable), reverse=True):
            nxt = total + size
            if nxt <= args.family_problems and nxt not in reachable:
                reachable[nxt] = (total, k)
        if args.family_problems in reachable:
            break
    if args.family_problems not in reachable:
        raise SystemExit(f"cannot select exactly {args.family_problems} whole-family problems; use a different target or improve grouping")
    selected_fams = set(); cur = args.family_problems
    while cur:
        prev, k = reachable[cur]  # type: ignore[misc]
        selected_fams.add(k); cur = prev
    family_indices = {i for k in selected_fams for i in fams[k]}
    remaining_by_family = [g for k, g in enumerate(fams)
                           if k not in selected_fams and k not in quarantined_families and len(g) >= 2]
    if len(remaining_by_family) < args.unseen_problems:
        raise SystemExit(f"only {len(remaining_by_family)} eligible multi-problem families")
    unseen_families = rng.sample(remaining_by_family, args.unseen_problems)
    unseen_indices = {rng.choice(g) for g in unseen_families}
    if family_indices & unseen_indices or quarantine & (family_indices | unseen_indices):
        raise RuntimeError("frozen panels overlap each other or the quarantine")
    if any(len(set(g) - unseen_indices) == 0 for g in unseen_families):
        raise RuntimeError("a within-family reservation removed its entire family")

    family_rows = []
    for k in sorted(selected_fams, key=lambda x: ids[fams[x][0]]):
        g = fams[k]
        family_rows.append({"family_id": hashlib.sha256("\n".join(sorted(ids[i] for i in g)).encode()).hexdigest()[:16],
                            "problem_ids": sorted(ids[i] for i in g), "size": len(g),
                            "approximate_family_membership": "all rows connected by source alias, exact normalized statement, specific source proof declaration name, or token 3-shingle Jaccard >= 0.82"})
    family_ids = sorted(ids[i] for i in family_indices)
    unseen_ids = sorted(ids[i] for i in unseen_indices)
    args.output.mkdir(parents=True)
    (args.output / "heldout_ids.json").write_text(json.dumps({"problem_ids": sorted(family_ids + unseen_ids)}, indent=2)+"\n", encoding="utf-8")
    (args.output / "family_holdout.json").write_text(json.dumps({"problem_ids": family_ids, "families": family_rows}, indent=2)+"\n", encoding="utf-8")
    (args.output / "unseen_holdout.json").write_text(json.dumps({"problem_ids": unseen_ids, "family_ids": {ids[i]: hashlib.sha256("\n".join(sorted(ids[j] for j in fams[next(k for k,g in enumerate(fams) if i in g)])).encode()).hexdigest()[:16] for i in sorted(unseen_indices)}}, indent=2)+"\n", encoding="utf-8")
    quarantine_ids = sorted(ids[i] for i in quarantine)
    (args.output / "quarantine_ids.json").write_text(json.dumps({"problem_ids": quarantine_ids}, indent=2)+"\n")
    (args.output / "excluded_ids.json").write_text(
        json.dumps({"problem_ids": sorted(family_ids + unseen_ids + quarantine_ids)}, indent=2)+"\n")
    all_families = [dict(problem_ids=[ids[i] for i in g]) for g in fams]
    (args.output / "families.jsonl").write_text("".join(json.dumps(g)+"\n" for g in all_families))
    manifest = {
        "purpose": "deterministic EXP-031 TRAIN-only production candidate holdouts; not DEV/test",
        "seed": args.seed,
        "inputs": {"train": {"path": str(args.train), "sha256": sha256(args.train), "problems": n},
                   "dev_audit_only": {"path": str(args.dev), "sha256": sha256(args.dev), "problems": len(dev[0])},
                   "test_audit_only": {"path": str(args.test), "sha256": sha256(args.test), "problems": len(test[0])}},
        "method": {"family_signals": ["row IDs plus merged/source/alias IDs", "exact token-normalized statement", "same specific declaration name in reference proof", "token 3-shingle Jaccard >= 0.82, blocked by shingles occurring in <=40 rows"],
                   "selection": "seeded randomized exact subset-sum over whole inferred family sizes, then seeded sample of one individual problem per remaining family of size >=2",
                   "limits": ["Approximate family inference can miss related theorems with materially different statements or merge unrelated theorems sharing substantial text.", "Reference proof declaration names are a heuristic and are not semantic equivalence labels.", "Common shingles are deliberately ignored, reducing broad false links but potentially missing families.", "A problem may participate in only one connected-component family; transitive similarity can enlarge a family."],
                   "audit": "TRAIN checked against DEV and all protected test-pool variants for exact IDs, aliases and normalized statements. Entire overlapping inferred families are quarantined."},
        "counts": {"train_problems": n, "inferred_families": len(fams), "family_holdout_problems": len(family_ids), "family_holdout_families": len(selected_fams), "unseen_holdout_problems": len(unseen_ids), "unseen_source_families": len(unseen_families), "eligible_within_families": len(remaining_by_family), "quarantined_problems": len(quarantine), "remaining_train_problems": n-len(quarantine)-len(family_ids)-len(unseen_ids), "combined_holdout_problems": len(family_ids)+len(unseen_ids), "dev_problems": len(dev[0]), "test_problems": len(test[0]), "overlap_candidates_before_quarantine": {k: len(v) for k, v in overlaps.items()}, "remaining_protected_overlap": len(overlaps_any - quarantine)},
        "artifact_sha256": {f.name: sha256(f) for f in sorted(args.output.iterdir())},
        "artifacts": ["heldout_ids.json (combined explicit IDs)", "family_holdout.json (whole-family IDs and membership)", "unseen_holdout.json (64 individual IDs and source family IDs)"],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    try: main()
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr); raise SystemExit(2)
