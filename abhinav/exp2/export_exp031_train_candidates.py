#!/usr/bin/env python3
"""Export non-held-out EXP-031 TRAIN rows as unverified SFT candidates.

This is a data-selection/normalization utility only. It does not replay Lean,
produce tactic traces, or certify any proof. The supplied held-out manifest is
required and must be an explicit JSON list of problem IDs or {"problem_ids": [...] }.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def rows(path: Path) -> Iterator[dict[str, Any]]:
    with open_text(path) as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            yield row


def load_ids(path: Path) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload if isinstance(payload, list) else payload.get("problem_ids") if isinstance(payload, dict) else None
    if not isinstance(values, list) or not values or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("held-out manifest must be a non-empty JSON ID list or an object with non-empty problem_ids")
    ids = set(values)
    if len(ids) != len(values):
        raise ValueError("held-out manifest contains duplicate IDs")
    return ids


def normalized(row: dict[str, Any]) -> dict[str, Any]:
    required = ("id", "statement", "proofs")
    if any(key not in row for key in required):
        raise ValueError(f"TRAIN row missing required fields: {', '.join(k for k in required if k not in row)}")
    if not isinstance(row["id"], str) or not isinstance(row["statement"], str) or not isinstance(row["proofs"], list):
        raise ValueError(f"TRAIN row {row.get('id')!r} has invalid field types")
    merged_ids = row.get("merged_ids") or []
    if not isinstance(merged_ids, list) or any(not isinstance(value, str) for value in merged_ids):
        raise ValueError(f"TRAIN row {row['id']} has invalid merged_ids")
    proofs = []
    for proof in row["proofs"]:
        if not isinstance(proof, dict) or not isinstance(proof.get("id"), str) or not isinstance(proof.get("proof"), str):
            raise ValueError(f"TRAIN row {row['id']} has malformed proof record")
        proofs.append({"id": proof["id"], "source": proof.get("source"), "proof": proof["proof"]})
    return {
        "id": row["id"],
        "source_ids": list(dict.fromkeys([row["id"], *merged_ids])),
        "sources": row.get("sources", []),
        "group": row.get("group"),
        # Keep exact source text: whitespace can be meaningful in Lean syntax/comments.
        "statement": row["statement"],
        "proofs": proofs,
        "candidate_status": "unreplayed_unverified",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Pinned EXP-031 TRAIN JSONL or JSONL.GZ")
    parser.add_argument("--dev", type=Path, required=True, help="Pinned EXP-031 DEV JSONL or JSONL.GZ, used only for overlap check")
    parser.add_argument("--heldout-ids", type=Path, required=True, help="JSON list or {problem_ids:[...]} with reserved TRAIN problem IDs")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; must not already exist")
    args = parser.parse_args()
    heldout = load_ids(args.heldout_ids)

    train_ids: set[str] = set()
    dev_ids: set[str] = set()
    train_count = train_proofs = candidate_proofs = 0
    args.output.mkdir(parents=True, exist_ok=False)
    out_path = args.output / "train_candidates.jsonl"
    try:
        with out_path.open("x", encoding="utf-8") as out:
            for raw in rows(args.train):
                row = normalized(raw)
                if row["id"] in train_ids:
                    raise ValueError(f"duplicate TRAIN problem ID: {row['id']}")
                train_ids.add(row["id"])
                train_count += 1
                train_proofs += len(row["proofs"])
                if row["id"] not in heldout:
                    candidate_proofs += len(row["proofs"])
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        for raw in rows(args.dev):
            if not isinstance(raw.get("id"), str):
                raise ValueError("DEV row missing string id")
            if raw["id"] in dev_ids:
                raise ValueError(f"duplicate DEV problem ID: {raw['id']}")
            dev_ids.add(raw["id"])
    except Exception:
        out_path.unlink(missing_ok=True)
        args.output.rmdir()
        raise

    train_dev_overlap = sorted(train_ids & dev_ids)
    heldout_missing = sorted(heldout - train_ids)
    heldout_dev_overlap = sorted(heldout & dev_ids)
    if train_dev_overlap or heldout_missing or heldout_dev_overlap:
        out_path.unlink(missing_ok=True)
        args.output.rmdir()
        raise SystemExit(json.dumps({"train_dev_overlap": train_dev_overlap[:20],
                                    "heldout_ids_missing_from_train": heldout_missing[:20],
                                    "heldout_dev_overlap": heldout_dev_overlap[:20]}, indent=2))

    record = {
        "purpose": "EXP-031 TRAIN candidate export; not Lean-replayed and not SFT-ready",
        "train_path": str(args.train), "train_sha256": sha256(args.train),
        "dev_path_overlap_check_only": str(args.dev), "dev_sha256": sha256(args.dev),
        "heldout_manifest": str(args.heldout_ids), "heldout_sha256": sha256(args.heldout_ids),
        "counts": {"train_problems": train_count, "train_proofs": train_proofs,
                   "heldout_problems": len(heldout), "candidate_problems": train_count - len(heldout),
                   "dev_problems": len(dev_ids), "train_dev_overlap": 0,
                   "candidate_proof_records": candidate_proofs},
        "output": str(out_path), "output_sha256": sha256(out_path),
    }
    (args.output / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record["counts"], indent=2))


if __name__ == "__main__":
    main()
