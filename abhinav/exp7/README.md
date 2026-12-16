# Exp 7 · Matched Lean hint experiments

B200 job **2430** uses the 64 saved TRAIN states from [Exp 6](../exp6/README.md). All three experiments use the frozen Exp 2 Qwen2.5-0.5B SFT checkpoint. They share the same theorem order, opening prompt format, sampling seeds, and rollout budget. Each experiment saves a separate raw attempt file and score summary.

| Experiment | Text in the shared opening hint field | Output folder |
| --- | --- | --- |
| Relevant hint | Qwen3-8B sees the current Lean goal and verified reference tactic and writes a short mathematical hint. The student sees the hint. | `hints-2430/relevant/` |
| Neutral filler | Generic text without mathematical advice, trimmed to approximately the relevant hint's token count. | `hints-2430/neutral/` |
| Shuffled hint | A teacher hint from a different TRAIN theorem, paired by similar token length. | `hints-2430/shuffled/` |

This is a frozen-student experiment with reference-informed hints. It measures what the student can do when given a hint. Each state gets four attempts per experiment. Each attempt has up to five moves, 128 generated tokens per move and 512 across the attempt. The extra text is presented only for the opening move. Lean checks every move and independently checks any finished proof.

The comparison reports accepted opening moves, proof attempts verified by Lean, and theorem-level pass@1 and pass@4 on the common TRAIN states. It records verifier interruptions and separately counts results on states whose hints pass a simple text screen for prose and literal reference-tactic repetition. The screen does not establish mathematical relevance on its own. No DEV or TEST examples enter this run.

The [launcher](hints.slurm) and [runner](matched_hints.py) save the state receipt, generated hints, raw attempts, and combined summary under `hints-2430/`. Progress is in `matched-hints-2430.log`.

[Experiment index](../README.md)

## Results

Job 2430 finished in 23m 04s. All three experiments scored the same 64 TRAIN states with no verifier exclusions. The results were recounted from the saved attempts.

| Experiment | Lean-accepted opening moves | Complete proof pass@1 | Complete proof pass@4 |
| --- | ---: | ---: | ---: |
| Relevant hint | 172/256 (67.19%) | 42/64 (65.63%) | 49/64 (76.56%) |
| Neutral filler | 192/256 (75.00%) | 42/64 (65.63%) | 49/64 (76.56%) |
| Shuffled hint | 152/256 (59.38%) | 37/64 (57.81%) | 49/64 (76.56%) |

Relevant hints helped relative to shuffled hints on the first try. They tied neutral filler on both complete-proof metrics, and neutral filler produced more Lean-accepted opening moves. This is a frozen-student TRAIN comparison from supplied states with a five-move budget.
