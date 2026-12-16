# Exp 4 · Can a teacher help Qwen2.5 learn to prove theorems?

In Exp 2, we taught Qwen2.5-0.5B to imitate the next move in a verified Lean proof. Here the same model proposes its own moves and learns from a numerical reward. We are keeping Qwen3.5's protected TEST run for later. This experiment runs on the B200 and uses TRAIN for updates and DEV for comparison.

The GRPO comparison builds on Exp 4's terminal-only checkpoint and is tracked in [Exp 5](../exp5/README.md).

## Revised teacher reward

B200 job **2405** finished in **1h 34m 14s**. It started from the original Exp 2 SFT checkpoint and followed the exact saved curriculum from job 2397 in the same order. It uses the same 254 matched theorem states after omitting the two earlier Lean timeouts. The terminal-only and SFT controls come from job 2397's completed evaluation. The revised teacher evaluated the same 96 DEV theorems with the same seeds, proof limits, and 120-second live Lean timeout. All three took DEV without hints.

| Training event | Credit given |
| --- | --- |
| Lean independently accepts a complete proof | The +1 terminal reward contributes to the update across the attempt, relative to the other tries. |
| A teacher-endorsed move passes Lean and adds relevant new evidence | Up to +0.2, applied only to the generated tokens of that move. |
| A move copies a fact already in the Lean context | The intermediate bonus is blocked. The comparison uses Lean's rendered hypothesis type and ignores the local name. |
| Later move fails after an endorsed move | It inherits no teacher bonus from the earlier move. |

For example, the old rule paid for `have h₀ : p.Prime := by assumption` on `c20875` even though `hp : Nat.Prime p` was already in scope. The revised rule blocks that bonus. If an attempt earns a valid intermediate bonus and all four tries fail to close, only the credited move gets a positive update from that bonus.

| Qwen2.5-0.5B checkpoint | DEV pass@1 | DEV pass@4 |
| --- | ---: | ---: |
| Original SFT | 20/96 (20.83%) | 31/96 (32.29%) |
| Terminal-only RL | 18/96 (18.75%) | 28/96 (29.17%) |
| Revised teacher RL | 17/96 (17.71%) | **33/96 (34.38%)** |

The revised teacher model solved **two more theorems within four tries** than SFT and **five more** than terminal-only RL. On the first try it solved three fewer than SFT and one fewer than terminal-only RL. At pass@4, it gained five theorems and lost three relative to SFT. These results come from one run on a matched DEV panel and count whole proofs verified by Lean.

![Revised teacher RL whole-proof DEV scores and TRAIN completions by round](revised-2405/results.png)

In round 1, the revised arm completed 29 of 128 attempts from reference prefixes. It awarded 46 move-local bonuses and blocked one copied fact. On `c20835`, `have h3 : p ≠ 2 := hp1` restated the existing `hp1 : p ≠ 2`. The saved attempt shows why it was blocked. I also checked all 476 round-one moves against the rule that the teacher bonus changes the weight of only the move that earned it. [Round-one attempts](revised-2405/round-01/attempts.jsonl)

![Previous curriculum run, showing training feedback and whole-proof DEV scores](curriculum-2397/results.png)

[Revised training code](revised_rl.py) · [B200 launcher](revised.slurm) · [Report generator](revised_report.py)

The run saved `revised-2405/round-*/teacher.safetensors`, metrics, and full attempt records. The [full comparison table](revised-2405/results.md) shows completions, bonuses and blocked copies across all eight rounds. The [DEV summary](revised-2405/dev-2405/summary.json) links the reused controls and lists the solved theorem IDs. The live log is `revised-rl-2405.log`.

### Why pass@4 rose while pass@1 fell

The three models each made four separately sampled attempts on the same 96 DEV theorems. The attempt number labels the sample. It does not provide feedback from the earlier attempts.

| First successful attempt | Original SFT | Terminal-only RL | Revised teacher RL |
| --- | ---: | ---: | ---: |
| Attempt 1 | 20 | 18 | 17 |
| Attempt 2 | 7 | 6 | 8 |
| Attempt 3 | 2 | 3 | 6 |
| Attempt 4 | 2 | 1 | 2 |
| Theorem solved at least once | 31 | 28 | 33 |

On `c37766`, the original SFT model solved attempt 1. The revised model's first attempt spent its token budget writing helper facts. On attempt 3 it proved every element squares to one with `pow_card_eq_one` and closed the proof with `orderOf_dvd_iff_pow_eq_one`. On `c25320`, both controls went 0/4, while the revised model solved attempt 3 using `exists_prime_orderOf_dvd_card` and `Nat.card_zpowers`. On `c38580` the SFT model solved on its first attempt, while both RL models went 0/4. In the revised model's first attempt, Lean rejected a power-monotonicity argument with a type mismatch and the attempt exhausted its token budget.

Across all 384 attempts per model, the revised arm had 63 accepted proofs, SFT had 65, and terminal-only RL had 60. The revised checkpoint solved more distinct theorems than either control, but more of its successes were one-offs. It solved 17 theorems on just one of four attempts. The SFT and terminal-only counts were 10 and 9. This supports improved coverage under retries for this checkpoint. The effect on first-try reliability is negative in this run, and the counts alone cannot isolate which reward change caused the differences.

A follow-up should recheck the same models with several decoding seeds on DEV, logging the first successful attempt, token use and Lean rejection recovery. Then compare the copy filter alone, move-local credit alone and the combined revision with the same training curriculum. Use DEV to decide changes. Keep the protected comparison fixed.

### Protected TEST

Job **2419** was stopped after 6h 40m at the project owner's request. The revised checkpoint completed the primary pass with 60/1,706 pass@1 and 103/1,706 pass@4. I verified four saved attempts for each of the first 408 of 581 context-recovery problems. That phase added one solve within four attempts. Resume from problem 409 after adding support for resuming the context phase. Terminal-only evaluation is pending. The saved attempts, panel receipts and logs remain under `protected-2419/`.


B200 job **2419** evaluates the frozen revised and terminal-only checkpoints on the protected panel. The SFT reference comes from the existing matched Exp 2 primary and context-recovery attempts. The primary and recovery passes use the pinned panel, theorem order, sampling and proof budgets from those runs. The final comparison reports both the common Lean-scorable set and the full published 2,316-theorem union, alongside general and number-theory slices. The launcher records the checkpoint hashes, raw attempt files and final summary. See [protected TEST launcher](protected_compare.slurm) and `rl-protected-2419.log`.

## Continuation audit

Job **2404** tests whether teacher-scored moves help the original Exp 2 SFT student finish a proof. The audit uses 48 distinct TRAIN states from job 2397, including 36 ordinary endorsed moves, six rewarded copies of existing facts, three `use 0` witness choices, and three other endorsed witness moves. The zero-witness group is kept separate from the endorsed moves. A zero witness can be valid, and the audit measures the consequences of taking it.

From each saved Lean state, one arm is required to take the recorded move first and the other can choose its own first move. The fixed SFT model generates the continuation in both arms. Each gets up to five moves including the opening, 128 new tokens per move and 512 across an attempt. We sample four attempts per arm and check finished proofs independently in Lean. The audit records solves on the first attempt, solves in any of four, and states where only one arm solved. This measures short-range usefulness for the SFT student on these saved TRAIN states. It leaves the student's weights, DEV, and protected TEST outside the audit.

Job 2404 finished in **9m 07s**. All 48 state pairs ran and the counts were verified from the saved attempts.

| TRAIN audit group | Forced move pass@1 | Student choice pass@1 | Forced move pass@4 | Student choice pass@4 |
| --- | ---: | ---: | ---: | ---: |
| Ordinary endorsed moves | 7/36 | 5/36 | 10/36 | 7/36 |
| Copied facts | 1/6 | 0/6 | 1/6 | 1/6 |
| Zero-witness moves | 0/3 | 0/3 | 0/3 | 0/3 |
| Other endorsed witness moves | 0/3 | 0/3 | 1/3 | 1/3 |

Of the 36 ordinary endorsed states, three closed only when the student was forced to take the recorded opening, and none closed only when the student chose its own opening. Across all categories, the forced branch solved 12/48 states within four attempts and the student-choice branch solved 9/48. Every difference at pass@4 came from the ordinary endorsed group. The near-term completion test is small and uses selected TRAIN states, so it measures the value of supplying these moves to the frozen SFT model under this budget. Whether training on those moves improves teacher-free DEV remains open.

The next RL comparison should remove duplicate facts from bonus eligibility and apply the teacher bonus to the verified move that earned it. The terminal proof reward can still apply across the attempt. Preserve the same TRAIN curriculum and teacher-free DEV settings when comparing checkpoints.

The [audit runner](continuation_audit.py) and [Slurm launcher](continuation_audit.slurm) save the selected states, actual continuation moves and counts under `continuation-2404/`. The progress log is `continuation-audit-2404.log`.

## 256-theorem follow-up

B200 job **2397** launched with both reward arms starting from the same Exp 2 SFT checkpoint. The saved plan in `curriculum-2397/inputs.json` contains 256 distinct TRAIN theorem IDs, the exact reference proof and starting context for each, the reward audit receipt, and the baseline checkpoint hash.

| Rounds | TRAIN theorems | Starting point | Maximum new moves per attempt |
| --- | ---: | --- | ---: |
| 1–2 | 64 | A verified prefix with three reference moves left | 4 |
| 3–4 | 64 | After the first reference move | 6 |
| 5–8 | 128 | The theorem statement | 8 |

Each arm samples four attempts per theorem with at most 128 new tokens per move and 512 across an attempt. The two arms use the same theorem order, prefix, sampling and update settings. For each theorem, we compare each attempt's reward to the average of the other three. Terminal reward is 1 for a complete proof that passes independent Lean checking. For the teacher arm, Qwen3-8B can award up to 0.2 per attempt for a verified intermediate move. The teacher checks at most the first two eligible moves, and its text is not included in the student's training prompt. If Lean times out or the verifier process dies during training, both arms omit that theorem from the update and log it. Each round records how often rewards differ among attempts and how often the student completes the proof.

The runner saves both checkpoints every 32 theorems, with the most recent optimizer state available for resuming. The selected student layers use a learning rate of `1e-5`. The original SFT model and both final RL checkpoints then take the same 96-theorem DEV evaluation, with the same seeds, no teacher hints, and the same live Lean timeout. Protected TEST is reserved.

| File | What to look for |
| --- | --- |
| [rl_curriculum.py](rl_curriculum.py), [curriculum.slurm](curriculum.slurm) | Training and the three-arm evaluation launcher. |
| `teacher-curriculum-2397.log` | Rolling job progress. The evaluator labels terminal-only as `base`, teacher-guided as `trained`, and the original SFT model as `sft`. |
| `curriculum-2397/round-*/metrics.json` and `attempts.jsonl` | Training completions, bonus counts, and the actual student moves. |
| `curriculum-2397/round-*/{terminal,teacher}.safetensors` | The saved query and value projection weights. Combine them with the SFT checkpoint in the receipt. |
| `curriculum-2397/dev-2397/summary.json` | The final pass@1 and pass@4 comparison. |

Job 2397 finished in **2h 46m 36s**. All eight checkpoint pairs were saved. Two TRAIN theorems timed out in Lean and were excluded from both arms, leaving 254 paired states and 1,016 attempts per arm. On TRAIN, the teacher bonus produced mixed rewards on 159 states compared with 52 for terminal-only RL. The teacher arm finished 99 attempts and the terminal-only arm finished 103, including attempts that started from a reference prefix.

All three models evaluated the same 96 DEV theorems without teacher hints. We recounted the scores from the saved attempts and verified that the panel matches Exp 2.

| Qwen2.5-0.5B checkpoint | Pass@1 | Pass@4 |
| --- | ---: | ---: |
| Original SFT | **20/96 (20.83%)** | **31/96 (32.29%)** |
| Terminal-only RL | 18/96 (18.75%) | 28/96 (29.17%) |
| Teacher-guided RL | 16/96 (16.67%) | 27/96 (28.13%) |

The teacher provided a training signal on more states, but its final checkpoint solved fewer DEV theorems than both the terminal-only arm and the original SFT checkpoint.

[Training and DEV results figure](curriculum-2397/results.png). Regenerate it with `python3 plot_run.py curriculum-2397 --dev-summary curriculum-2397/dev-2397/summary.json --output curriculum-2397/results.png`.

## 24-theorem smoke run

## What we compare

| Model | What it learns from |
| --- | --- |
| Exp 2 SFT checkpoint | The starting point. It previously solved 20 of 96 DEV theorems on its first try and 31 of 96 within four tries. |
| Terminal reward | An independently checked complete proof earns 1. Other moves earn 0. |
| Teacher reward | The same complete-proof reward. An intermediate move can earn 0.2 if Lean accepts it, the state is new, and the teacher identifies a useful change with high confidence and quotes a new line from Lean's goals. |

For this smoke run, we load a prefix from a verified reference proof and ask for one new move. Each arm starts from the same Exp 2 Qwen2.5-0.5B SFT checkpoint. We sample four moves from the same state, compare each move's reward with the average for the other three, and use that difference to update the student's attention weights. Each round has eight theorem states and one possible optimizer update. We run three rounds and train only the query and value projections in the last two layers so the checkpoint files fit on the server. This is a test of the training setup and the reward signal. It gives the model a head start during training, whereas DEV starts each proof from the theorem statement.

## Data and teacher

- **Training** uses 24 distinct theorems from Exp 2's 119,265 fitting rows in `../../full-train/data/sft_train.jsonl`. The run saves the exact theorem, proof and move IDs. Lean reopens each saved state before taking a new action. These rows trace back to frozen TRAIN on `data/exp031-splits-v2` at `8ee3c1c89fa244a8c3e460925aee2b1a22d6018a`.
- **Teacher audit** uses eight states drawn from Exp 2's 1,166 held-out loss-check rows, `../../full-train/data/sft_val.jsonl`. We replay the known useful move, an invalid move, a move that does nothing and a move that adds an irrelevant fact. We check whether the teacher can identify useful progress and whether the reward rules withhold credit from the controls.
- **DEV** is the same 96-theorem panel as Exp 2, `../../dev-comparison/panel.json`. Each arm attempts whole proofs without the teacher, with up to 16 moves and 512 generated tokens across each attempt, capped at 128 tokens per move. Pass@1 counts proofs accepted on the first try. Pass@4 counts theorems with at least one accepted proof across four tries.
- **Protected TEST** stays sealed for this experiment. Exp 3's Qwen3.5 TEST evaluation is deferred.
- The teacher is **Qwen3-8B** at revision `b968826d9c46dd6066d109eabc6255188de91218`. We save the failed move when available, Lean's error, the theorem, and the before and after goal states. We also save the teacher's diagnosis, hint, confidence, progress label and quoted evidence.

The first live audit (job 2378) produced readable JSON for all 24 records, but only one of eight verified intermediate moves earned a bonus under the first rule. The teacher sometimes called a failed move or an unchanged state useful. Lean's checks blocked credit in both cases. We then widened the evidence rule to include useful new hypotheses as well as new goals, and added an irrelevant-hypothesis control. Job 2379 reruns the audit before training. It requires at least 27 of 32 readable responses, credit for at least two of eight verified intermediate moves, and zero credit on the controls. It passed with 32 of 32 readable responses, bonuses on 3 of 8 verified intermediate moves, and zero bonuses across 24 controls. The longest teacher prompt used 2,473 tokens and peak reserved GPU memory was 16.04 GiB.

Teacher judgment is imperfect. A verified change can still be a detour. The hints are retained for a separate repair comparison. It starts from real Qwen2.5 moves that Lean rejected. One arm sees the Lean error, and the other sees the same error plus a short teacher hint. Both get up to four tries at the next move. We count repairs that make a verified change or finish the proof. We also count independently checked complete proofs separately. This comparison measures the immediate help a hint provides, with the student's weights fixed.

## Files and results

All three training rounds completed in job 2379, and all six round checkpoints were saved. The teacher-guided arm had 2, 5, and 4 theorem states with mixed rewards. The terminal-only arm had 0, 2, and 2. The teacher awarded 17 bonuses across 96 sampled moves. Both arms verified 47 completions from the supplied prefixes.

Job 2379 stopped in DEV when Lean timed out on `c30775`. The first resume (job 2384) stopped during setup because the relocated evaluator could not find the shared Lean checker. The launcher now includes the project directory in its Python import path. Job 2385 rebuilds both final checkpoints from the saved layer weights and reuses the first 72 terminal-only results. It evaluates the last 24 terminal-only problems and all 96 teacher-guided problems with a 120-second live Lean tactic timeout. The reused results were checked under the original 30-second timeout. The final proof check, panel, sampling, and move and token budgets stay the same.

Job 2385 completed in 22 minutes 54 seconds. Both arms evaluated all 96 DEV theorems without hints. Counts below are independently verified complete proofs, recounted from the saved attempt files.

| Qwen2.5-0.5B checkpoint | Pass@1 | Pass@4 |
| --- | ---: | ---: |
| Exp 2 SFT starting point | 20/96 (20.83%) | 31/96 (32.29%) |
| Terminal-only RL | 16/96 (16.67%) | 29/96 (30.21%) |
| Teacher-guided RL | 18/96 (18.75%) | 30/96 (31.25%) |

Teacher-guided RL solved two more theorems on the first try and one more within four tries than terminal-only RL. Both RL checkpoints scored below the original SFT checkpoint. This run used 24 TRAIN states and at most three optimizer updates per arm. It shows that the bonus creates an extra training signal. The DEV results give no evidence of improvement over SFT.

[Training and DEV results figure](run-2379/results.png)

Job 2379's first round used eight states and 32 sampled moves per arm. Because both arms still had identical weights and seeds, they made identical moves and closed 20 proofs from the supplied prefixes. Every state offered either four completions or zero, so terminal-only rewards gave no way to prefer one sampled move over another within a state. Two teacher bonuses made two states useful for an update. For example, on `c9434`, Lean accepted the student's new fact `h_k_mul_ge_one : k * m ≥ 1`, while the proof still had work left. This is a check that the extra reward can create a training signal. Whole-proof DEV scores determine whether that signal helps.

| File | What it contains |
| --- | --- |
| [teacher_audit.py](teacher_audit.py) | Reopens verified states, asks the teacher for structured feedback and checks when a bonus is allowed. |
| [rl_smoke.py](rl_smoke.py) | Samples student moves, checks them with Lean, learns from the two reward rules and saves trainable weights after each round. |
| [smoke.slurm](smoke.slurm) | Runs the audit, both training arms and teacher-free DEV on the B200. Submit it from this directory with `sbatch smoke.slurm`. |
| [plot_run.py](plot_run.py) | Plots reward coverage, complete proofs, and DEV scores once available. Run on a machine with Matplotlib. |
| [hint_smoke.py](hint_smoke.py), [hints.slurm](hints.slurm) | The paired repair comparison. Submit with `sbatch hints.slurm` after the training job frees the student GPU slot. |
| `teacher-rl-2379.log` | Progress and any errors for the submitted run. |
| `audit-2379/feedback.jsonl` | Actual Lean records and the teacher's responses. |
| `run-2379/inputs.json`, `moves.jsonl`, `metrics.jsonl` | Selected theorem states, generated moves and rewards, and the round-by-round summary. These appear after the audit passes. |
| `run-2379/*-round-*.safetensors` | The updated weights for the selected layers. They are loaded into the Exp 2 SFT checkpoint recorded in `inputs.json`. |
| [resume_dev.slurm](resume_dev.slurm), `teacher-dev-2385.log` | Checkpoint restore and resumed DEV evaluation. |
| `run-2379/dev-resume-2385/summary.json` | Whole-proof results from the resumed evaluation. The evaluator calls the terminal arm `base` and the teacher arm `trained`. |

Generate the figure with `python3 plot_run.py run-2379 --dev-summary run-2379/dev-resume-2385/summary.json --output run-2379/results.png`. Compare the number of groups with mixed rewards, the rate of Lean rejections and verified state changes, and how often teacher bonuses fire. Plot those by round alongside the number of fully verified proofs. Plot DEV pass@1 and pass@4 for both arms and the unchanged SFT starting point. The pilot is small enough that the absolute number of proofs and which theorems changed matter more than small percentage differences.
