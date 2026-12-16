# Exp 8 · Qwen3.5 replicas of Exp 4–7

Every replica starts from the original [Exp 3 Qwen3.5-0.8B SFT checkpoint](../exp3/README.md). Each retains its Qwen2.5 result for comparison. The state selection, prompts, teacher revision, reward rules, rollout budgets, and run seeds come from the corresponding original experiment. Each new run records the checkpoint and source receipt hashes.

| Original run | Qwen3.5 replica | Matched inputs and measurements |
| --- | --- | --- |
| Exp 4, one-move RL smoke (2379 and resumed DEV 2385) | [Smoke launcher](repeat_smoke.slurm) | Same 24 TRAIN states, four moves per state, terminal-only and original teacher reward arms, same 96 DEV theorems. |
| Exp 4, curriculum REINFORCE (2397) | [RL launcher](repeat_rl.slurm), arms `terminal` and `teacher` | Same 256 planned TRAIN states in the saved order, same two exclusions, matched teacher-free DEV. |
| Exp 4, continuation audit (2404) | [Continuation launcher](repeat_continuation.slurm) | Exact 48 TRAIN states and saved opening moves. Compare supplying the recorded move with letting the frozen student choose. |
| Exp 4, revised teacher RL (2405) | [RL launcher](repeat_rl.slurm), arm `teacher_local` | Same TRAIN schedule, copied-fact filter, and bonus assigned only to the move that earned it. Same 96 DEV theorems. |
| Exp 4, protected TEST (2419, stopped partway) | [Protected launcher](repeat_protected.slurm) | Same 2,316 published theorem IDs, order, proof budget and pinned context-recovery plan. Run after the matching checkpoints exist. The original 2.5 comparison was incomplete. |
| Exp 5, terminal GRPO (2426) | [RL launcher](repeat_rl.slurm), arm `grpo` | Same 256 planned TRAIN states and two exclusions. Compare GRPO, terminal REINFORCE, and frozen SFT on the same 96 DEV problems. |
| Exp 6, RLP diagnostic (2429) | B200 job 2431, `exp6_rlp/` | Exact 64 TRAIN states, hidden reference tactics, and original seeds. The student samples its own thoughts. |
| Exp 7, matched hint comparison (2430) | B200 job 2431, `exp7_hints/` | Exact same 64 states and the exact teacher, neutral and shuffled text that Qwen2.5 received. |

The teacher-only audit in Exp 4 has no student weights and is shared. Each RL run stores per-round projections and metrics. The primary metrics are complete-proof pass@1 and pass@4; frozen hint comparisons also track accepted opening moves. The evaluation uses the Exp 4 proof budget and exact DEV panel; the 24-state smoke's historical retry used a longer timeout for part of its panel, so the replica logs the common 120-second limit for all its DEV cases.

The model uses its native tokenizer and Exp 3 non-thinking chat template. Qwen3.5 interleaves attention types; the update selects Q and V projections in its last two full-attention layers. For Qwen2.5 those projections were in the final two transformer layers. The smoke checks that this mapping and the original DEV generation settings fit the B200 GPU slice. Any practical change to these settings must be recorded before comparing results.

Job **2431** completed the matched-hint comparison. All numbers below were recounted from 768 attempts on the original 64 states.

| Qwen3.5 hint condition | Lean-accepted opening moves | Proof pass@1 | Proof pass@4 |
| --- | ---: | ---: | ---: |
| Relevant | 193/256 | 46/64 | 53/64 |
| Neutral | 203/256 | 43/64 | 51/64 |
| Shuffled | 190/256 | 46/64 | 53/64 |

Relevant and shuffled hints tied on complete proofs. Neutral filler produced the most accepted opening moves. On this one fixed panel there is no completion advantage attributable specifically to relevant hints.

The RLP phase of job 2431 stopped during Qwen3.5 positional encoding in reference scoring. [Job 2432 retry](repeat_rlp_retry.slurm) reuses the same thoughts and scores them through the text model with explicit positions. It finished all 64 states. Counts below were independently recounted from the saved attempts.

| Qwen3.5 RLP condition | Mean hidden-tactic reward | Lean-accepted opening moves | Proof pass@1 | Proof pass@4 |
| --- | ---: | ---: | ---: | ---: |
| No thought | 0.00 | 197/256 | 46/64 | 50/64 |
| Generated thought | +0.90 | 194/256 | 45/64 | 52/64 |
| Shuffled thought | +0.87 | 185/256 | 44/64 | 52/64 |

Generated and shuffled thoughts tied on complete proofs within four tries. The no-thought control had the most accepted opening moves and first-attempt solves. [Raw summary](repeat-2432/exp6_rlp/summary.json)

Job 2433 finished the 24-state RL smoke training and saved all three checkpoint rounds. Job 2434 started the matched DEV evaluation, saved the first 48 terminal-only problems, and stopped on a live Lean timeout on `c20816`. [Job 2435](resume_smoke_dev.slurm) resumes from those saved attempts. It keeps the 120-second timeout and marks any interrupted attempt as unsuccessful, then restores the other active Lean proofs on that worker. The longer RL runs and continuation audit remain staged.

[Experiment index](../README.md)

### Qwen3.5 RL smoke DEV results

Job 2435 completed DEV using all 96 original theorems and four attempts per model per theorem. The terminal-only arm reused the first 48 saved results from job 2434. Lean timed out on some attempts of theorem `c20816`. Those attempts count as unsuccessful. The evaluator restored the other active proofs and finished all three arms.

| Qwen3.5-0.8B checkpoint | Pass@1 | Pass@4 |
| --- | ---: | ---: |
| Original SFT | 16/96 (16.67%) | 37/96 (38.54%) |
| Terminal-only RL | 27/96 (28.13%) | 35/96 (36.46%) |
| Teacher-guided RL | 18/96 (18.75%) | 38/96 (39.58%) |

These scores were recounted from the raw attempts and the DEV panel matched the original byte for byte. The baseline here was evaluated alongside the RL arms with the Exp 4 evaluator. [Score summary](smoke-2433/dev-2435/summary.json)

### Full 256-theorem Qwen3.5 comparison

B200 jobs **2443**, **2449**, and **2464** share one run directory, `full-rl-2443`. The comparison trains terminal-only REINFORCE, original teacher-guided REINFORCE, revised teacher credit, and terminal GRPO from the same Exp 3 SFT checkpoint. It uses the 256 saved TRAIN theorems in order and the two matched exclusions. Each arm writes per-round BF16 projection snapshots, metrics and raw attempts. The active arm also saves its latest full-precision optimizer and projection state for interruption recovery.

After training, the job evaluates all four RL checkpoints and untouched Qwen3.5 SFT on the same 96 DEV theorem IDs and four attempts each. It verifies the panel against the original receipt. Timeout recovery records an interrupted attempt as unsuccessful and restores the other active proofs for that worker. The current resume log is `qwen35-full-rl-2464.log` and the expected scores file is `full-rl-2443/dev-2464/summary.json`. [Full comparison launcher](full_rl_suite.slurm)

Job 2442 sampled the first round and stopped before saving an update. Qwen3.5 reused invalid positional state when the optimizer scored a move after generation. The retry scores text tokens with explicit positions through the text backbone. Its REINFORCE objective, GRPO objective and Lean rollout code use the same rewards and settings.

Job 2443 saved seven terminal-only training rounds. During round eight, an identical retry timed out checking a generated tactic. Job 2449 resumes from the saved round seven optimizer and weights. Training now records an interrupted tactic or whole-proof check as an unsuccessful attempt, restarts Lean, and replays the accepted moves of the other attempts before continuing. This recovery applies to all remaining training rounds and keeps the original per-tactic timeout, rollout budgets and DEV panel. [Resume launcher](resume_full_rl_2443.slurm)

Job 2449 recovered from tactic timeouts on `c8631` and `c5550`, saved terminal-only round eight, and began original teacher-guided training. The round eight log counts both interrupted attempts as unsuccessful.

### Job 2449 storage failure and cleanup

On 6 December 2026, job 2449 completed terminal-only and original teacher-guided training. It stopped while writing the revised teacher-guided round five optimizer checkpoint. The valid round four `commit.pt` remained available for resuming. The incomplete round five `commit.tmp` was archived during cleanup. GRPO and DEV had yet to start.

A separate SFTP write to a temporary file in the same round five directory also failed and left only 24,576 bytes. At that time, the shared filesystem reported 13.3 TB free and over 442 million free inodes. The earlier Exp 3 storage check recorded a 100 GiB quota for this account. This points to the account quota. The current quota could not be read directly through the login shell, and Slurm rejected the diagnostic job because the account's student GPU slice was already occupied. The temporary SFTP probe and unused diagnostic launcher were removed.

The following redundant smoke logs were removed from the B200. Paths are relative to the project root. The three nonempty logs were copied to `/private/tmp/lean-exp8/b200-smoke-log-archive` on the local machine first.

| Removed server file | Bytes | Reason |
| --- | ---: | --- |
| `abhinav/exp8/qwen35-smoke-2433.log` | 6,532 | Smoke checkpoints and metrics give the training record. |
| `abhinav/exp8/qwen35-smoke-dev-2434.log` | 3,365 | The DEV retry and timeout are documented above. |
| `abhinav/exp4/teacher-dev-2384.log` | 614 | The setup retry stopped at an import error before scoring. Job 2385 has the completed evaluation. |
| `abhinav/exp8/smoke-2433/lean.log` | 0 | Empty. |

The four logs contained 10,511 bytes. This cleanup alone cannot make room for an approximately 109 MiB optimizer checkpoint while retaining the previous one during the save.

The follow-up cleanup removed two stale files from the pip download cache and the incomplete checkpoint write. That reclaimed 994,596,785 bytes (about 949 MiB). I verified a 512 MiB write in the same checkpoint directory and removed the test file. All valid projection snapshots and the round four optimizer checkpoint were present when job 2464 was submitted.

| Additional server file removed | Bytes |
| --- | ---: |
| `~/.cache/pip/http-v2/1/d/f/7/f/1df7ff85593e3007cc51186bb2280a0e25dcfee5b324ee7e9e2c6fc9` | 786 |
| `~/.cache/pip/http-v2/1/d/f/7/f/1df7ff85593e3007cc51186bb2280a0e25dcfee5b324ee7e9e2c6fc9.body` | 889,046,175 |
| `abhinav/exp8/full-rl-2443/teacher_local/round-05/commit.tmp` | 105,549,824 |

The incomplete file is archived locally as `/private/tmp/lean-exp8/job-2449-round-05-incomplete.pt`. Job 2464 exports the two completed models from their saved projections, resumes the revised teacher arm at round five, trains GRPO, and runs the comparison on the frozen DEV panel.

### PPO experiment plan

The question is whether a learned value prediction for each Lean state helps turn training feedback into more complete proofs. GRPO estimates how good an attempt was from other attempts at the same starting state. PPO can estimate the expected return at each state from a learned critic. Both can use a clipped policy update. The project already has a pinned TRL PPO adapter and a one-action Lean PPO runner. The historical GPU pilot hit a wrapper compatibility error, and a focused recheck found non-finite loss when a PAD-first sample left the policy with no valid tokens. The recorded CPU fix is a useful test fixture for a Qwen3.5 port. [Prior repo protocol](https://github.com/RavulapalliManas/efficient-rl-small-formal-reasoners/blob/main/docs/EXPERIMENT_HISTORY.md#exp-022) · [PPO paper](https://arxiv.org/abs/1707.06347)

| Stage | Comparison | What we measure |
| --- | --- | --- |
| GPU smoke | 24 original TRAIN states from the smoke receipt. Start from Exp 3 SFT, train the same Q/V projections, and fit a scalar value head on the text backbone's proof-state representation. Include a mixed-reward group, an all-failure group, and PAD-first and EOS-first cases. | Finite losses and gradients, correct token masks, stored behavior log-probability agreement, known learned update, checkpoint reload, GPU memory and wall time. |
| Main trial | PPO and terminal GRPO on the same saved 256-theorem curriculum and matched 254-state set, with the same starting SFT, four sampled attempts, verifier, terminal rewards, two optimizer passes per batch, and frozen SFT comparison. Use the same policy clipping and SFT KL coefficient initially. | Teacher-free DEV pass@1 as the primary metric, pass@4, paired gained/lost theorems, generated tokens, Lean calls, GPU time, clipping, SFT KL, value error and calibration by curriculum phase. |
| Replication | Repeat both arms from SFT with fresh training seeds if the pilot gives a promising difference. Use the same fixed set of DEV decoding seeds for every checkpoint. | Variation across seeds, paired proof-score differences, and recovery after Lean rejection. |

For the first PPO trial, one environment action is one generated Lean move. Store its pre-move state, exactly sampled token IDs, behavior log-probability, and critic value. Give +1 only after independent whole-proof verification. Use relative advantages computed from the critic and observed terminal outcome, with discount 1 and GAE lambda 0.95 as pilot settings. Fit the critic on the same rollout returns. The policy objective should exclude prompts, feedback text, and padding. Log attempts with no generated policy tokens and test that they produce finite reductions. Record how the critic behaves on all-failure groups, since it can supply different advantages even with equal terminal rewards. Use the same generated-token budget and report extra critic cost alongside the scores. Teacher bonuses belong in a subsequent matched ablation after the terminal-only comparison.

## 24-state PPO smoke test

B200 job **2483** completed in 4 minutes and 4 seconds. It started from the same Exp 3 Qwen3.5-0.8B SFT weights and used the same 24 saved TRAIN starting states as the earlier RL smoke. It sampled four one-move attempts per state, then made two PPO updates on the sampled batch. Lean's independent whole-proof verifier supplied the reward. The batch covered two states with both successes and failures and ten states where all four attempts failed.

| Check | Result |
| --- | --- |
| Training attempts | 96, including 53 completed proofs from the supplied TRAIN prefixes before any update |
| Change in policy and value weights | Largest absolute change was about 0.000020 in each |
| Replay of frozen policy scores | Maximum token log-probability difference was 0 before the first update |
| Padding and end-of-sequence checks | Passed, including the shared PAD/EOS token used by this checkpoint |
| Reload | Restored the updated policy weights, value head, and six optimizer state entries. A fresh model reproduced the saved token scores and values on four examples. |
| Peak CUDA memory allocated | 3.55 GiB |

Jobs 2480 and 2481 stopped before a parameter update because repeated scores differed on the fused path. In job 2482, an identical-input GPU probe reproduced that variation. With deterministic settings and the Transformers PyTorch reference kernels, the three probe examples replayed exactly. Job 2483 uses that configuration for sampling, PPO scoring, and reloading. The checks cover a one-move TRAIN setup. The longer curriculum and DEV performance are separate tests.

[Smoke code](ppo_smoke.py) · [Slurm launcher](ppo_smoke.slurm) · [Input receipt](ppo-smoke-2483/inputs.json) · [Raw attempts](ppo-smoke-2483/attempts.jsonl) · [Summary](ppo-smoke-2483/summary.json) · B200 checkpoint `abhinav/exp8/ppo-smoke-2483/checkpoint.pt`

## Full Qwen3.5 PPO run

B200 job **2495** starts from the Exp 3 Qwen3.5-0.8B SFT checkpoint. It checks the same SFT and curriculum hashes as job 2464's GRPO arm. It uses the same ordered 256-theorem curriculum, including the same two exclusions, leaving 254 starting states. Each state gets four proof attempts and the original move and token budgets. Lean rewards a completed proof after an independent check.

PPO fits a value head to predict whether a proof attempt will finish. It uses the value predictions at consecutive moves to assign credit to earlier moves, with discount 1 and GAE lambda 0.95. It runs two clipped policy updates per rollout batch and uses the frozen SFT checkpoint as the reference for the KL penalty. PPO uses the PyTorch reference kernels tested in the smoke run. The earlier GRPO training used the fused kernels. The DEV comparison uses the original evaluator for PPO and reuses the verified GRPO and SFT attempt records from job 2464, with the same panel, sampling settings and Lean timeout.

The run directory is `ppo-full/`. Every round saves its policy projections, attempts and metrics. The latest round also saves the full-precision projections, value head and optimizer in `commit.pt` for resuming. The resume log is `qwen35-ppo-full-2496.log`. The final score table will be in `ppo-full/dev-2496/comparison.json`.

Job 2495 saved round one and then failed during the first optimizer step of round two. The checkpoint save reused Adam's live state dictionaries when moving tensors to CPU. The save now builds separate CPU copies, leaving the live state on CUDA. Job **2496** resumes from the round one policy, critic, and optimizer state. It keeps the same rollout and evaluation settings.

[Training code](ppo_curriculum.py) · [Slurm launcher](ppo_curriculum.slurm)

## PPO, GRPO, and SFT on protected TEST

B200 job **2497** uses the final round-eight PPO and GRPO policy projections and the frozen Exp 3 Qwen3.5-0.8B SFT checkpoint. The launcher verifies all checkpoint hashes. Each model runs on the same published union of **2,316 unique theorems**, with four attempts per theorem and the existing Lean verifier and proof budgets. After the primary pass, the job applies the pinned source context to the same 581 previously unscored problems for each model. The comparison reports the shared set Lean could open for all three models and the full published denominator.

Progress is in `qwen35-ppo-test-2497.log`. The `ppo-protected-2497/` directory holds checkpoint receipts, model-specific logs and attempt records, and the final `summary.json`.

[Slurm launcher](ppo_protected.slurm) · [Checkpoint checks and scoring](ppo_protected.py)

## Curriculum follow-up from the trained PPO model

B200 job **2595** starts both arms from the full-precision policy and value weights in the final Qwen3.5-0.8B PPO checkpoint. Both arms reset Adam at the start of the follow-up. The schedule reuses the same 256 planned TRAIN states and the same two exclusions, leaving 254 starting states. It begins with a longer supplied proof prefix, moves to a short supplied prefix, and ends with the theorem alone.

| Arm | Training |
| --- | --- |
| Supervised practice then PPO | One ordered pass over a Lean-verified next move for each of the 254 states. The model sees the same opening prompt as in PPO, and the supervised update scores only the reference answer tokens. Then it runs PPO on the same ordered states. |
| PPO only | Start PPO immediately on the same 254 states. |

Both PPO runs use the same seeds, rollout budgets, terminal Lean rewards and fixed original SFT reference for their KL penalty. They log proof completions, Lean outcomes and optimizer metrics per training round. After training the job compares both arms and their starting PPO checkpoint on the same 96 DEV problems using full-proof pass@1 and pass@4. This comparison measures the addition of supervised practice to a fixed curriculum. The effect of curriculum order would require a separate ordering control.

Logs are in `qwen35-ppo-curriculum-2595.log`. Results and checkpoints are under `curriculum-followup/`. Each active run retains its latest full training checkpoint. Both arms keep midpoint and final policy snapshots and full-precision final policy and value weights. The supervised arm also saves its verified examples, training losses and pre-PPO weights. The initial launch, job 2593, stopped during the storage check. The retry uses a smaller checkpoint footprint.

[Slurm launcher](curriculum_followup.slurm) · [Supervised practice code](curriculum_sft.py) · [PPO training code](ppo_curriculum.py)
