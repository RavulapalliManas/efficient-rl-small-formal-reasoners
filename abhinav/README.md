# Lean proof experiments

| Experiment | Starting model | Data used to update the model | Evaluation and status |
| --- | --- | --- | --- |
| [Exp 1 · Early DEV-data SFT](exp1/README.md) | Qwen2.5-0.5B-Instruct | Supervised examples built from the source DEV split. | Historical Windows pilot. |
| [Exp 2 · TRAIN-data SFT](exp2/README.md) | Qwen2.5-0.5B-Instruct | Verified proof moves from frozen TRAIN. 119,265 fitting rows and 1,166 separate loss-check rows. | Fixed 96-theorem DEV panel and protected TEST. The final checkpoint is the parent of Exp 4 and Exp 5. |
| [Exp 3 · Qwen3.5 TRAIN-data SFT](exp3/README.md) | Qwen3.5-0.8B Base | Same Exp 2 source rows, with 118,842 fitting and 1,163 loss-check rows after Qwen3.5 token limits. | Fixed 96-theorem DEV panel. Protected TEST deferred. |
| [Exp 4 · Interactive REINFORCE](exp4/README.md) | Exp 2 Qwen2.5 SFT checkpoint | Student-generated moves on frozen TRAIN theorem states. A 24-theorem smoke run preceded the 256-theorem curriculum. | Terminal-only and teacher-guided runs. Teacher-free DEV. Protected TEST job 2419 was stopped with partial results saved. |
| [Exp 5 · GRPO](exp5/README.md) | Exp 2 Qwen2.5 SFT checkpoint | Same 256 planned TRAIN theorems and order as Exp 4. The same two Lean timeouts are excluded for a matched 254-state comparison. | Job 2426 finished on the B200. Compare with the Exp 4 terminal-only REINFORCE control and original Exp 2 SFT on the same 96 DEV theorems. |
| [Exp 6 · RLP-style proof-state diagnostic](exp6/README.md) | Frozen Exp 2 Qwen2.5 SFT checkpoint | 64 distinct TRAIN states with hidden verified next moves. This pilot scores the reward before training. | B200 job 2429 completed. Compares generated thoughts, no thoughts and shuffled thoughts. |
| [Exp 7 · Matched hint experiments](exp7/README.md) | Frozen Exp 2 Qwen2.5 SFT checkpoint | Same 64 TRAIN states as Exp 6. No weight updates. | B200 job 2430 finished. Separate relevant, neutral and shuffled hint runs compare accepted opening moves and complete proofs. |
| [Exp 8 · Qwen3.5 SFT checkpoint repeats](exp8/README.md) | Frozen or trainable Exp 3 Qwen3.5 SFT checkpoint | Match the Exp 4–7 TRAIN inputs and evaluation settings. | Completed frozen diagnostics, four RL arms, PPO, and the PPO curriculum follow-up. Includes matched DEV and protected TEST results. |

**How the data is used.** In SFT, the model sees a verified proof state and learns to reproduce the reference next move. In Exp 4 and Exp 5, reference proofs supply the starting context for early curriculum stages. The model generates its own moves and receives rewards. Both experiments reuse the Exp 2 checkpoint for initialization.

| TRAIN curriculum | Planned theorems | Where the student starts |
| --- | ---: | --- |
| Late proof prefix | 64 | Three reference moves before the end |
| Short proof prefix | 64 | After the first reference move |
| Theorem start | 128 | From the statement with no reference moves supplied |

The fixed panel of 96 DEV theorems is used for the full-proof comparisons in Exp 2–5 and Exp 8. The separate SFT loss-check rows are from held-out TRAIN families. Exp 1 predates this protocol and drew its supervised data from the source DEV split.


## Start here for peer review

- [Presentation](lean-proof-experiments.pptx) walks through a real SFT proof and summarizes Exp 2–8.
- [Fixed 96-theorem DEV panel](exp2/dev-comparison/panel.json) lists the exact problems and evaluation settings. [Original dataset manifest](../data/exp031_splits_v4/manifest.json) and [protected TEST lists](../data/exp031_testsets_v2/) describe the source splits.
- [Exp 2 proof builder](exp2/build_full_traces.py), [verified fit rows](exp2/full-train/data/sft_train.jsonl.gz), [loss-check rows](exp2/full-train/data/sft_val.jsonl), and [input manifest](exp2/full-train/data/manifest.json) show exactly what SFT consumed. Exp 3 used those same source rows and reapplied its tokenizer and length limits.
- [RL curriculum receipt](exp4/curriculum-2397/inputs.json) records the 256 planned TRAIN states and their order. See the experiment READMEs for later exclusions, round metrics and run settings.
- Run `python3 abhinav/verify_scores.py` from the repository root to reproduce the published Exp 2 and Exp 3 DEV scores and the Exp 2 protected TEST scores from the saved attempts. It runs on CPU and requires only Python.

### Checkpoints and run artifacts on the B200

Paths below are relative to the original project directory, `~/projects/lean-prover-b200.yRKngM`. Use the run receipts to identify the weights before comparing scores. Raw weights, optimizer states and environment caches stay on B200 storage.

| Run | B200 location | Record in this checkout |
| --- | --- | --- |
| Exp 1 Windows pilot | See the [historical note](exp1/README.md). | The original Windows artifacts have yet to be recovered. |
| Exp 2 SFT | `full-train/student/` | [Milestone list](exp2/full-train/student/checkpoints.tsv) and [training record](exp2/full-train/student/run.json) |
| Exp 3 SFT | `abhinav/exp3/run-2313/student/final/` | [Input receipt](exp3/run-2313/student/inputs.json) and [training record](exp3/run-2313/student/run.json) |
| Exp 4 Qwen2.5 REINFORCE | `abhinav/exp4/curriculum-2397/` and `abhinav/exp4/revised-2405/` | [Original run inputs](exp4/curriculum-2397/inputs.json) and [revised run inputs](exp4/revised-2405/inputs.json) |
| Exp 5 Qwen2.5 GRPO | `abhinav/exp5/grpo-2426/` | [Run inputs](exp5/grpo-2426/inputs.json) |
| Exp 6–7 | `abhinav/exp6/rlp-2429/` and `abhinav/exp7/hints-2430/` | Fixed-model diagnostics with [thought results](exp6/rlp-2429/summary.json) and [hint results](exp7/hints-2430/summary.json) |
| Exp 8 Qwen3.5 RL and PPO | `abhinav/exp8/full-rl-2443/` and `abhinav/exp8/ppo-full/` | [Exact TEST checkpoint paths and hashes](exp8/ppo-protected-2497/checkpoints.json) |
| Exp 8 PPO curriculum follow-up | `abhinav/exp8/curriculum-followup/` | [Paired DEV results](exp8/curriculum-followup/dev-2595/comparison.json) |
