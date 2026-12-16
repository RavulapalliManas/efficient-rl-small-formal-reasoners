# EXP-031 TRAIN-only stepwise SFT on B200

Status: preparation only. No training or verification jobs have been launched.

## What is available

- The pinned branch `data/exp031-splits-v2` at `8ee3c1c89fa244a8c3e460925aee2b1a22d6018a` contains `data/exp031_splits_v4/train.jsonl.gz` (36,298 problems, 44,322 proof records), DEV and test files. Use a clean checkout on the B200.
- EXP-031 TRAIN rows include `id`, `statement`, `group`, and `proofs[{id,source,proof}]`. Thus the pinned train split contains all source proof text; a LeanDojo archive is not needed for this experiment.
- The existing `scripts/train/run_sft.py` consumes `sft_train.jsonl` / `sft_val.jsonl` in chat `messages` format and uses PyTorch 2.8.0, Transformers 4.57.1, TRL 0.24.0. It saves milestones and writes an input receipt.
- Pinned-repo `scripts/data/build_sft_data.py` builds LeanDojo Benchmark 4 data, not EXP-031. Local `/Users/abhinav/Documents/Codex/2026-11-23/re/work/build_sft_data.py` is the EXP-1 DEV builder and emits whole-proof rows. Neither is suitable for this TRAIN-only stepwise experiment. Pinned-repo `scripts/data/replay_training_proofs.py` is LeanDojo-specific. Local `/Users/abhinav/Documents/Codex/2026-11-23/re/work/` is historical EXP-1; its runner paths target Windows `F:\lean`.

## Required preparation before launch

1. Restore/checkout the pinned repository into a clean Linux working directory and hash the source train file. Copy only the TRAIN source into staging. Do not use DEV or test proof rows as training material.
2. Build two derived TRAIN-only family holdouts before constructing examples: reserve 400 eligible problems from entire theorem families and 64 problems from families left in TRAIN. Persist the exact IDs, family/group mapping and hashes. Remove both from all SFT examples. These are experiment protection panels, not DEV.
3. Add/adapt a builder for the EXP-031 schema. Select one reference proof per eligible theorem (deterministic documented rule), split complete declarations into header and tactic body, parse tactic blocks, and retain stable theorem/proof IDs. Replay source proofs under Lean `v4.10.0-rc1` + mathlib `29dcec074de168ac2bf835a77ef68bbe069194c5`; save a trace only when every action is accepted and states are available. Emit per-step prompt = current goal/hypotheses and completion = next verified tactic block, with theorem-level identity. Exclude failures, forbidden constructs, unresolved/unsupported traces, token-over-limit records and held-out families. Bound examples per theorem. Store exclusions/counts and hashes in a manifest.
4. Use the same goal-state/action format for train and evaluation. Keep DEV strictly for choosing settings and model checkpoints. For the initial pass, choose one fixed training budget and schedule steps for 25/50/75/100% token milestones in the SFT config. Keep a separate model and output directory for every run.
5. On the B200 node, verify the pinned Lean/mathlib build and checker are present, and install the repo's pinned training dependency group on Python 3.12. The checkout does not include the Linux Lean toolchain, compiled mathlib, checker or REPL binary. The repository history records archive receipts for these assets. Confirm the archive is still available or stage an equivalent pinned runtime before tracing. Do not begin the full run until those inputs and the replayed-data manifest exist.

### Offline candidate export (available now)

`export_exp031_train_candidates.py` streams TRAIN and DEV JSONL (plain or gzip), requires an explicit held-out problem-ID manifest, rejects duplicate IDs and any TRAIN/DEV or held-out/DEV overlap, verifies that every reserved ID occurs in TRAIN, then writes normalized non-held-out TRAIN rows with canonical and merged source IDs, group, sources and full proof strings. The source statement is preserved verbatim because Lean whitespace can be significant. The output is deliberately marked `unreplayed_unverified`; it is an input to a future trace builder, not the SFT runner. Before invoking it, produce `heldout_ids.json` from the frozen whole-family reservation (list of IDs or `{"problem_ids": [...]}`) and materialize the pinned repository files. If the scripts are staged under the repository root, run this inside an authorized allocation:

```bash
"$HOME/.venvs/lean-prover-b200/bin/python" abhinav/experiments/b200/export_exp031_train_candidates.py \
  --train data/exp031_splits_v4/train.jsonl.gz \
  --dev data/exp031_splits_v4/dev.jsonl \
  --heldout-ids "$HOME/projects/exp031/heldout_ids.json" \
  --output "$HOME/projects/exp031/train_candidates"
```

It creates `train_candidates.jsonl` and `manifest.json` in a new output directory and refuses to overwrite an existing directory. A successful export establishes only split disjointness and source provenance; Lean replay, step/state tracing and token filtering remain required before any SFT training.

## Training interface once the data builder is ready

Expected invocation from the clean repo root:

```bash
"$HOME/.venvs/lean-prover-b200/bin/python" scripts/train/run_sft.py \
  --config "$HOME/projects/exp031/sft_train_config.json" \
  --data "$HOME/projects/exp031/sft_stepwise" \
  --model "$HOME/projects/models/Qwen2.5-0.5B-Instruct" \
  --output "$HOME/projects/runs/exp031-sft-05b-seed1"
```

The data directory must contain verified `sft_train.jsonl` and `sft_val.jsonl` with the runner's `messages` and `format` fields. Create the config after measuring the prepared dataset's token counts. `run_sft.py` checks tokenizer token budgets and refuses truncation. Review its milestone semantics against the intended token percentages before launch; the callback saves at exact optimizer steps, so token-to-step conversion must be calculated from the materialized dataset and effective batch size.

## Blocker to stepwise SFT

There is no ready-to-run EXP-031 proof trace/state builder in the checked-in scripts or this local workspace. The core missing work is deterministic theorem-context reconstruction plus Lean replay/tracing of source tactics into valid before/after states, including multi-line tactic-block boundaries. Whole-proof SFT is possible with small schema adaptation, but would not meet the requested stepwise SFT design and should not be substituted silently.
