# Teaching a small model to write proofs in Lean

Can a small language model learn to finish a math proof if we show it what a correct next move looks like? We tried this with Qwen2.5-0.5B-Instruct. On the same 96 development problems, the original model solved none. After training, the model solved **20 on the first try and 31 within four tries**. The protected test is a separate, broader evaluation.

If you're new to Lean, start with the proof below. It is a real example from the run's TRAIN corpus. You can follow it on paper, read the rows we saved, and then see what the model actually did during evaluation.

- [Write your first proof](#1-one-proof-on-paper-and-in-lean)
- [Turn proofs into training data](#2-from-reference-proofs-to-training-examples)
- [Train the model](#3-what-the-model-learns)
- [Evaluate complete proofs](#4-how-evaluation-works)
- [Reproduce the experiment](#6-recreate-the-experiment)

## Files for peer review

Start with the [real three-move TRAIN proof](examples/monitoring-next-moves.jsonl) and [two fit rows the model trained on](examples/training-next-moves.jsonl). Trace those rows through the [builder](build_full_traces.py) and the [SFT entry point](../../scripts/train/run_sft.py). The [frozen split manifest](frozen-splits-20261201/manifest.json) records problem counts, exclusions, and input hashes. The [generated-data manifest](full-train/data/manifest.json) records the exact training files.

The [DEV summary](full-train/student/dev-100/summary.json) is on the same 96 problems as Exp 3. For protected TEST, read the [original job 2303 summary](protected-test-2303/summary.json) and the [corrected job 2306 summary](protected-test-setup-2306/summary.json). Each directory contains its panel and saved attempts. The corrected summary includes `scores_with_original`, which combines the two jobs without counting any problem twice.

From the extracted review folder, run `python3 abhinav/verify_scores.py` to replay the score arithmetic against the saved records. To rerun training and Lean proof checking, use [Section 6](#6-recreate-the-experiment). [Score checker](../verify_scores.py)

## 1. One proof on paper and in Lean

Lean is a programming language with a proof checker. You state a theorem in a precise syntax, then supply a proof. Lean checks every step against the definitions and facts in scope. **Mathlib** is the library we import to get standard mathematics, including natural numbers, primes, and facts about them.

In an ordinary proof, you might write “since $p$ is prime, $p\ge2$.” In Lean, primality is an assumption you can refer to by name and use with a library lemma. While you work, Lean shows a **goal state**. Above `⊢` are your current facts. Below it is the statement you still need to prove. A **tactic** is an instruction that uses those facts or changes the goal. If it opens subgoals, you have to finish those too.

### The problem on paper

**Claim.** If $p$ is a prime natural number, then $p^6\ne1$.

**Proof.** A prime natural number is at least 2. If $p^6=1$, then $p^6\ge2^6=64$, which contradicts the equality. Therefore $p^6\ne1$.

### The actual Lean proof from TRAIN

These are the three recorded moves for reference `c22486_p0`. The builder named the checked theorem `train_c22486`. This example's rows were held out to monitor training loss. Section 2 also shows a row the model actually trained on. [Original three rows](examples/monitoring-next-moves.jsonl)

```lean
import Mathlib

theorem train_c22486 (p : ℕ) (hp : Nat.Prime p) : p ^ 6 ≠ 1 := by
  intro h
  have : p ≠ 1 := hp.ne_one
  simp_all [pow_succ, Nat.Prime.ne_zero]
```

| Lean text | How to read it |
| --- | --- |
| `import Mathlib` | Load the mathematics library. |
| `theorem train_c22486` | Give this theorem a name. |
| `(p : ℕ) (hp : Nat.Prime p)` | Let `p` be a natural number and call the assumption that it is prime `hp`. |
| `: p ^ 6 ≠ 1` | State what we need to prove. |
| `:= by` | Begin a proof written as tactics. Indent the tactics below it. |
| `intro h` | Inequality here means “equality implies a contradiction.” Assume the equality and call it `h`. The new goal is `False`. |
| `have : p ≠ 1 := hp.ne_one` | Add a fact to the local context. The library lemma `Nat.Prime.ne_one` applied to `hp` gives that fact. |
| `simp_all [pow_succ, Nat.Prime.ne_zero]` | Simplify the goal and assumptions together. Use the power recurrence `pow_succ` and the fact that a prime is nonzero. Lean closes the contradiction. |

After the first tactic, the next prompt contains this part of the state:

```text
p : ℕ
hp : Nat.Prime p
h : p ^ 6 = 1
⊢ False
```

The paper proof used a numerical lower bound. The saved Lean proof used simplification. Both establish the same statement. To see how Lean responds to an incomplete proof, remove the last tactic in a scratch copy and check it again. It should show the goal that remains.

Once the pinned environment in [Section 6](#6-recreate-the-experiment) is ready, save the Lean block as `ProofDemo.lean` in the experiment directory. On the B200, run this in the same authorized Bash allocation where you set up Lean:

```bash
(cd mathlib4 && lake env lean ../ProofDemo.lean)
```

This checks one file and uses no GPU. If you're editing in a Lean-enabled editor, put your cursor after `intro h` to see the new goal.

## 2. From reference proofs to training examples

### Where the problems came from

A **problem** is a theorem statement. A **reference proof** is one supplied solution to that theorem. A **training example** is one next move within a verified reference proof. One problem can have several reference proofs, and one proof can produce several training examples. In `c22486_p0`, `c22486` identifies the problem and `c22486_p0` identifies the reference recorded for this trace.

The dataset checkout was branch `data/exp031-splits-v2` at commit `8ee3c1c89fa244a8c3e460925aee2b1a22d6018a`.

| Data | Size | What we used it for |
| --- | --- | --- |
| TRAIN · `data/exp031_splits_v4/train.jsonl.gz` | 36,298 problems and 44,322 reference proofs | The source of examples. The builder saw 35,828 problems after exclusions. |
| Fit rows · `full-train/data/sft_train.jsonl` | 119,265 moves from 33,673 proofs | Update the model. |
| Loss-check rows · `full-train/data/sft_val.jsonl` | 1,166 moves from 339 proofs | Measure how well the model predicts known reference moves on held-out TRAIN families. |
| DEV · `data/exp031_splits_v4/dev.jsonl` | 493 problems, of which 96 are in the fixed evaluation list | Compare the original and fine-tuned model on full proofs. |
| Protected TEST · `data/exp031_testsets_v2/` | 1,000 general and 1,557 number theory, with 241 shared, for 2,316 distinct problems | A broader full-proof check for the final checkpoint. |
| Test pool · `data/exp031_splits_v4/test_pool.jsonl` | 7,188 problems | Check TRAIN for overlap and retrieve the Lean statements for the published TEST lists. |

The review copy keeps the original [fit rows](full-train/data/sft_train.jsonl.gz) as a gzip file alongside the [loss-check rows](full-train/data/sft_val.jsonl). To use them with a launcher that expects plain JSONL, run `gzip -dc sft_train.jsonl.gz > sft_train.jsonl` in a separate run data directory after copying the gzip file there. The decompressed file and the validation file match the hashes in the [build manifest](full-train/data/manifest.json).

### Why we removed 470 TRAIN problems

We wanted two sets for future experiments and also had to remove overlaps with evaluation data. A **family** is a group of possibly related statements. The split script groups problems using aliases, specific names from reference proofs, identical tokenized statements, and similar runs of three tokens. This catches some variants and can miss mathematically equivalent problems with different wording.

| Excluded IDs | Why | Example and evidence |
| ---: | --- | --- |
| 400 | Reserve 393 complete families so we can later test generalization to families held out of training. | `c17257` and `c4504` were held out together. [Whole-family list](frozen-splits-20261201/family_holdout.json) |
| 64 | Reserve one problem from each of 64 other families so we can later test a new instance of a family still represented in TRAIN. | `c10094` was held out and its relative `c27463` stayed eligible. [Individual list](frozen-splits-20261201/unseen_holdout.json) · [Family memberships](frozen-splits-20261201/families.jsonl) |
| 6 | Remove TRAIN problems whose statements matched DEV or the test pool, plus the rest of their inferred families. | Four direct matches produced six quarantined IDs. [Quarantine list](frozen-splits-20261201/quarantine_ids.json) |

All three lists are disjoint, so **36,298 − 400 − 64 − 6 = 35,828**. The four direct matches were TRAIN `c1420` with DEV `c1421`, `c14437` with DEV `c14440`, `c2257` with DEV `c2266`, and `c4753` with test-pool `r271`. Quarantining the family of `c2257` also removed `c1598` and `c2250`. These matched by tokenized statement text. For instance, `c14437` and `c14440` both say that if $n>0$ and $72\mid n^2$, then $12\mid n$. [Exact 470 IDs](frozen-splits-20261201/excluded_ids.json) · [Input hashes and selection seed](frozen-splits-20261201/manifest.json)

### Walk through the trace builder

Start with one eligible problem. The builder checks that a reference proof's statement matches it. It opens a goal in Lean and tries the **first reference proof** move by move. If that reference fails, it tries the next reference for the same problem from the beginning. It keeps the first reference that passes and then moves on to the next problem.

While replaying a reference, the builder collects the state **before** a move and pairs it with the move about to be played. The following excerpt does the live check. The comments are added here to explain the code.

```python
# Turn the reference move into a block the Lean tactic interface can run.
wrapped = tactic_block(action)

# Send the move and the ID of the current goal to Lean. Wait up to 30 seconds.
response, _, _ = local.live.send({"tactic": wrapped, "proofState": state}, 30)

# Read the status and diagnostic. A missing goals field is an error.
# An empty goals list is valid and means Lean has no subgoals left.
code, detail = repl_output(response)
if code or response.get("sorries") or "goals" not in response:
    return None, "action_rejected: " + detail[:220]
```

A Lean **REPL** is a long-running Lean process that answers commands as we send them. A `proofState` is an ID for a goal and its context inside that process. The builder also rejects repeated open states, references that leave goals open, and extra moves after a proof closes.

When the last move closes the proof, the builder checks the entire proof again in a **separate, reusable Lean process**. It checks one declaration and inspects its axioms. Lean's `sorry` is a placeholder for a missing proof. The builder uses it internally only to obtain the original goal. A final proof that depends on such a placeholder cannot become a training example. The allowed axioms are the configured foundational ones, such as `Classical.choice`. [Trace builder and independent check](build_full_traces.py)

Here is how the counts add up:

- **34,035** eligible problems had at least one reference that passed. **1,793** did not. A rejection describes what happened to the supplied references under our replay rules.
- A saved row had to use **fewer than 2,048 chat tokens in total** and **at most 256 answer tokens**. A token is a piece of text produced by the model's tokenizer. The builder can shorten the displayed proof history and try the length check again. It dropped **17,649 rows** for length. **23** verified proofs had no row within the limit.
- The remaining proofs produced 119,265 fit rows and 1,166 loss-check rows. The builder assigns whole families to the two files, so moves from the same family stay together. [Build counts, error reasons, and file hashes](full-train/data/manifest.json)

### Read two rows that actually updated the model

Open the two saved rows for `c1_p0`. Each JSONL line is one record. The first message is what the model sees. The second is the answer it is trained to predict. The row also records the problem, reference, and move number. [Two original fit rows](examples/training-next-moves.jsonl)

| Move | Part of the state before the move | Saved answer |
| --- | --- | --- |
| 1 | `hm : ∃ g, orderOf g = m` | `obtain ⟨g, rfl⟩ := hm` |
| 2 | `g : G` and `hmn : (orderOf g).Coprime n`, with `hn : ∃ g, orderOf g = n` still available | `obtain ⟨g', rfl⟩ := hn` |

The first answer gives a name, `g`, to the object whose existence `hm` promises. The `rfl` pattern tells Lean to substitute `orderOf g` for `m`. The next prompt includes that change and the already accepted move. The second answer uses `hn` in the same way.

## 3. What the model learns

The starting model, **Qwen2.5-0.5B-Instruct**, has roughly half a billion learned parameters. A parameter is a number inside the model that affects its predictions. **Supervised fine-tuning** (SFT) adjusts these numbers using examples with known answers. In this experiment the answer is a checked Lean move.

The model reads the prompt and assigns a probability to the next token. During training it also sees the correct earlier answer tokens when predicting a later token. If it assigns the correct token probability $p$, that token contributes $-\log p$ to the loss. A correct token given probability 0.9 contributes about 0.105. One given 0.1 contributes about 2.303. Lower loss means the model assigned the actual answers higher probability. The training loss is computed over **answer tokens**. Prompt tokens still influence the predictions.

The data reader divides each row into `prompt` and `completion`. The training entry point gives those fields to TRL's `SFTTrainer`. TRL 0.24 defaults to answer-only loss for prompt–completion data. [TRL's SFT behavior](https://huggingface.co/docs/trl/v0.24.0/sft_trainer#train-on-completion-only)

```python
# The first message is the question. The remaining messages are the answer.
records.append(dict(prompt=row['messages'][:1], completion=row['messages'][1:], format=row['format']))
```

```python
# Pass the model, tokenizer, training data and held-out loss-check data to TRL.
# The callback saves weights at the scheduled training milestones.
trainer = SFTTrainer(model=model, args=settings, train_dataset=train, eval_dataset=val,
                     processing_class=tokenizer, callbacks=[Milestones(config["milestone_steps"])])
start = time.monotonic()
result = trainer.train()

# Save the final weights and the tokenizer that turns text into tokens.
trainer.save_model(str(args.output / "final"))
tokenizer.save_pretrained(str(args.output / "final"))
```

[Data reader](../../scripts/train/rl_components/sft.py) · [Training entry point](../../scripts/train/run_sft.py)

| Setting | What it meant in this run |
| --- | --- |
| **One epoch** | One pass through 119,265 fit rows. |
| **One row at a time, accumulate eight** | Work out how each row should change the model. Combine the signal from eight rows before making a weight update, with a smaller last group. That gives $\lceil119{,}265/8\rceil=14{,}909$ updates. |
| **Starting learning rate `1e-5`, cosine schedule, zero warmup** | Start at the configured update scale and reduce it toward zero over the epoch. |
| **BF16 mixed precision and gradient checkpointing** | Save memory during training. Gradient checkpointing recomputes some intermediate values during backpropagation. |
| **Seed `20261201`** | Record the starting point for the trainer's random choices. |
| **Checkpoints at 25%, 50%, 75%, and 100%** | Save model weights at updates 3,728, 7,455, 11,182, and 14,909. |

![Training loss, learning rate, answer-token accuracy and gradient norm over optimizer updates.](figures/training-curves.png)

The first logged loss was **0.4805** at update 745 and the last logged training loss was **0.1875** at 14,900. The held-out loss was **0.1883** on 1,166 rows, measured once at the end. Answer-token accuracy tells us how often the highest-scoring next token matched the saved answer. Gradient norm tracks the size of the training signal. These measurements concern next-move prediction. Full proof completion has its own metric below. [Config](full-train/student/config.json) · [Raw training log](full-train/student/run.json) · [Plot code](figures/plot_experiment.py)

### Where reinforcement learning fits

In **reinforcement learning** (RL), the model generates its own moves and receives a **reward**, a number that tells the optimizer how well an action or attempt did. A terminal reward might be 1 if Lean accepts the whole proof and 0 otherwise. A process reward might give partial credit for a Lean-verified intermediate move. The experiment in this README trains on reference answers using SFT. Lean feedback during evaluation goes into the next prompt while the weights stay fixed. The fixed Qwen3-8B teacher only ran a short feasibility check in job 2251. Its judgments did not affect these weights or scores.

## 4. How evaluation works

![Proof evaluation from initial Lean goal through model proposals, live checks, feedback, and a fresh full-proof check.](figures/proof-workflow.png)

1. **Open a theorem.** Lean must be able to read its statement and give us an initial goal. A problem that fails here is recorded as unscored. The model hasn't made a move.
2. **Start four independent attempts.** Each starts from the same initial goal. The evaluator can run attempts together in a batch. The four slot numbers still identify which outcome belongs to which attempt.
3. **Ask for one move.** The prompt contains the theorem, the current goal, and recent proof steps or errors. The model samples one response. If Lean accepts the move, the next prompt gets the new state. If it rejects the move and the attempt can continue, the next prompt includes the error. The evaluator can also undo a move according to its backtracking rules.
4. **Check the whole proof when the goals close.** Reconstruct the proof from the accepted path and replay it in a fresh Lean process. Require the final proof and its axiom check to pass. A partial proof can make progress and still score zero.
5. **Record the result.** An attempt that uses its turn or token budget, submits forbidden output, or is interrupted by a live Lean timeout or crash counts as unsuccessful. On timeout or crash, the evaluator replaces the Lean worker and restores the other attempts from the accepted moves they had already made.

| Limit | Where it applies |
| --- | --- |
| **16 turns** | One attempt, including failed moves. This bounds the number of model-to-Lean exchanges. The experiment did not compare other caps. |
| **128 new tokens** | One proposed move. The evaluator also trims it to the tokens remaining for that attempt. |
| **512 new tokens** | The whole attempt. Four moves of 128 tokens would use all 512. |
| **2,048 prompt tokens** | The input to any one call. The evaluator can omit older moves to fit and stops the attempt if the prompt still cannot fit. |

The sampler uses temperature 0.6, top-k 32, and top-p 1.0. Temperature controls how concentrated the token probabilities are. Top-k limits sampling to the 32 highest-scoring tokens, and top-p of 1.0 applies no additional cumulative probability cutoff. See the saved panel for the settings used for both DEV models. [DEV panel](dev-comparison/panel.json) · [TEST evaluator](evaluate_test.py)

### Read the implementation

This loop starts four independent copies of the same Lean goal. `range(ATTEMPTS)` runs four times and starts counting at zero. The code records `slot + 1` so the saved attempts are labeled 1 through 4.

```python
for slot in range(ATTEMPTS):
    # Copy the goal and proof path. Each try keeps its own history and token budget.
    tracks.append({"problem_id": item["problem_id"], "slot": slot + 1,
                   "episode": episode._branch(), "worker": worker,
                   "remaining": TOKEN_BUDGET, "actions": [],
                   "accepted": False, "stop": None})
```

Once Lean accepts a completed proof, the evaluator saves `accepted: true` and the proof text. The scores are calculated by problem. This excerpt selects the successful problem IDs for each metric.

```python
# Pool membership determines the denominator.
used = ids & eligible

# Include only the first attempt for pass@1.
first = sorted(pid for pid in used if attempts_by_problem[pid][1])

# Include the problem once if any of its four attempts passed.
four = sorted(pid for pid in used if any(attempts_by_problem[pid].values()))
```

**Pass@1** is the number of scorable problems solved in slot 1 divided by the number of scorable problems. **Pass@4** uses the same denominator and counts a problem if any of its four slots passes. On DEV, `c15077` passed in slot 3. It contributed one to pass@4 and zero to pass@1. Find it in the saved attempts and read the `actions`, `accepted`, and `proof` fields. [Final DEV attempts](full-train/student/dev-100/trained.jsonl)

The 96-problem DEV check took **16 minutes 43 seconds** for the final model. The full training run took **3 hours 13 minutes**. Training already has each complete target answer, so the GPU can score its tokens in parallel. During evaluation, generation happens token by token. The next turn also depends on Lean's response, and successful attempts need a separate full-proof check.

## 5. What happened in the experiments

The small trial in job 2256 used 169 training moves from 43 proofs. On 36 held-out loss-check rows, answer-token accuracy went from 70.5% to 79.6%, and loss fell from 1.407 to 0.801. Both models solved zero of the 96 DEV problems. The trained model made at least one Lean-accepted move that changed the goal on 76 problems. This gave us a reason to scale up the training data. [Small-run trace counts](live-work-2256/data/summary.json) · [Loss comparison](live-work-2256/comparison.json) · [Small-run DEV summary](dev-comparison/summary.json)

<!-- full-train-results -->
## Full TRAIN results

| Model | Pass@1 | Pass@4 |
| --- | ---: | ---: |
| Original 0.5B | 0/96 (0.0%) | 0/96 (0.0%) |
| 25% checkpoint | Incomplete | Incomplete |
| 50% checkpoint | Pending | Pending |
| 75% checkpoint | Pending | Pending |
| Final 0.5B | **20/96 (20.8%)** | **31/96 (32.3%)** |

B200 job **2264** finished training and scored the final checkpoint first. The 25% evaluation stopped at a Lean timeout after 48 problems. The 50% and 75% evaluations had yet to run. The four saved weights are on the cluster under `full-train/student/`. [Partial evaluation log](full-train/student/dev-25.log)
<!-- /full-train-results -->

<!-- protected-test-results -->
## Protected test results

The final trained 0.5B model got four tries per problem. Pass@1 counts solves on the first try. Pass@4 counts solves in any of four tries.

| Test set | Scored / listed | Pass@1 | Pass@4 |
| --- | ---: | ---: | ---: |
| General | 715/1000 | 14/715 (2.0%) | 24/715 (3.4%) |
| Number theory | 1175/1557 | 52/1175 (4.4%) | 95/1175 (8.1%) |
| Combined, distinct problems | 1706/2316 | 59/1706 (3.5%) | 108/1706 (6.3%) |

The two lists share 241 problems. The combined row counts each of those once.
The individual tries and full results are in /raid/home/abhinav_hari/projects/lean-prover-b200.yRKngM/protected-test-2303.

Lean stopped 3 attempts with a process failure and 45 with a timeout. These attempts count as unsuccessful.
<!-- /protected-test-results -->


### What changed when we recovered missing TEST problems

The first TEST job, 2283, stopped during a Lean crash at `r4742`. Job 2303 reused 1,296 completed problems and finished the original evaluation. It could score 1,706 of 2,316. The TEST labels overlap, so the combined row counts each theorem once. The number in the denominator is scoring coverage, and the report shows it alongside the solve rates.

Many original setup failures came from missing context. Some theorem files contain helper definitions or namespace settings before the theorem. For `r2353`, `open Finset` makes `Icc` available. For `r2566`, the original source defines a helper called `d`. The published TEST list stored the statements separately from that context. The recovery plan matched exact statements back to their pinned sources and selected 581 of the 610 unscored problems. It left out 24 with source axioms, two with proof placeholders, and three with conflicting source contexts. [Recovery inputs and exclusions](protected_test_setup_contexts.json)

Job 2304 restored enough context to open 580 goals, but observed zero solves. That result has a known evaluator bug. The Lean REPL stored the **incoming** environment for later proof moves. Adding helper definitions in the same command as the theorem could open the goal and then lose the definitions when running tactics. The saved attempts contained 4,215 move errors naming a helper expected in that problem's restored context, across 291 problems. Diagnostic job 2305 reproduced this with the helper `d` and with `ref`. [Diagnostic script](probe_test_context.slurm)

The corrected evaluator sends the context first, saves the new environment ID, and then opens the goal in that environment. For each problem it starts from the worker's base environment before loading the required context. The fresh final check uses that problem's same source context.

```python
if prefix:
    # Load source declarations into a child environment before opening the theorem.
    loaded, _, _ = repl.send({"cmd": prefix, "env": env_id}, 30)
    code, error = repl_output(loaded)
    if code or loaded.get("sorries"):
        return None, error or "source context contains a placeholder"
    env_id = loaded["env"]

# The proof state's starting environment now contains the helper definitions.
response, _, _ = repl.send({"cmd": universes + root + " := by\n  sorry", "env": env_id}, 30)
```

<!-- corrected-test-results -->
**Corrected rerun (job 2306).** Lean recovered **580 of 610 previously unscored problems**. The model solved **1 on the first try** and **1 within four tries** on the recovered subset. The summary below combines jobs 2303 and 2306.

| Test set | Scored / listed | Pass@1 | Pass@4 |
| --- | ---: | ---: | ---: |
| General | 977/1,000 | 15/977 (1.54%) | 25/977 (2.56%) |
| Number theory | 1,548/1,557 | 52/1,548 (3.36%) | 95/1,548 (6.14%) |
| Combined, counting shared problems once | 2,286/2,316 | 60/2,286 (2.62%) | 109/2,286 (4.77%) |

**30 listed problems remain unscored.** The 29 original exclusions and any remaining setup failures stay out of the scoring denominators. One of the setup failures, `r4967`, contains several theorem declarations and proof placeholders in a single exported statement.

On the B200, `protected-test-setup-2306/summary.json` holds both the rerun scores and the combined results. We verified the table again from the saved attempt outcomes and checked that the two jobs never score the same problem twice.
<!-- /corrected-test-results -->

### Recalculate the DEV numbers without a GPU

Run this with Python 3 from the directory containing this README. It checks that each problem has exactly four slots and then calculates the two rates from the saved outcomes. It works without loading a model or starting Lean.

```python
import json
from pathlib import Path

files = {
    "original": "dev-comparison/base.jsonl",
    "final": "full-train/student/dev-100/trained.jsonl",
}
for label, filename in files.items():
    by_problem = {}
    for line in Path(filename).read_text().splitlines():
        attempt = json.loads(line)
        slots = by_problem.setdefault(attempt["problem_id"], {})
        assert attempt["slot"] not in slots
        slots[attempt["slot"]] = attempt["accepted"]
    assert len(by_problem) == 96
    assert all(set(slots) == {1, 2, 3, 4} for slots in by_problem.values())
    first = sum(slots[1] for slots in by_problem.values())
    any_four = sum(any(slots.values()) for slots in by_problem.values())
    print(f"{label}: pass@1 {first}/96, pass@4 {any_four}/96")
```

## 6. Recreate the experiment

You can read the data examples, figures, and saved scores without cluster access. To actually run the experiment, use the B200 through Slurm and put the pinned source checkout, model, and Lean environment in a new working directory. Use the university's approved transfer and allocation procedures. On the student account, submit GPU jobs one at a time.

### Step 1 · Stage the files and tools

From the review copy, copy this README, the top-level scripts, the complete `frozen-splits-20261201/` and `dev-comparison/` directories, and `dev-comparison.log` into the new directory. For a fresh training run, use an empty `full-train/` output location. Keep the archived `full-train/` evidence in the review copy.

The setup commands below run in Bash inside a permitted Slurm allocation with the required network access. They use an isolated Python 3.12 environment and install PyTorch 2.8 with CUDA 12.8, Transformers 4.57.1, and TRL 0.24.0. Lean is pinned to **4.10.0-rc1** and Mathlib to `29dcec074de168ac2bf835a77ef68bbe069194c5`. Lake is Lean's build and project tool. The commands also pin the Lean REPL and starting model. [Python setup](setup_python.sh) · [Resolved package versions](requirements-resolved.txt) · [Lean setup](setup_lean.sh)


```bash
git clone --branch data/exp031-splits-v2 --single-branch \
  https://github.com/RavulapalliManas/efficient-rl-small-formal-reasoners.git repo
git -C repo checkout --detach 8ee3c1c89fa244a8c3e460925aee2b1a22d6018a
bash setup_python.sh
LEAN_PROJECT_ROOT="$PWD" bash setup_lean.sh
export PATH="$HOME/.local/share/lean-prover-b200/lean-4.10.0-rc1-linux/bin:$PATH"

git clone --branch v4.10.0-rc1 --single-branch \
  https://github.com/leanprover-community/repl.git repl-v4.10.0-rc1
git -C repl-v4.10.0-rc1 checkout --detach 37f85172abcf9e160089518913cb4114241a6970
(cd repl-v4.10.0-rc1 && lake build repl)

"${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python" -c \
  'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775", local_dir="student-qwen05b-7ae5576")'
```

### Step 2 · Check the proof, the splits, and a small training run

Start by running the example in Section 1. If you opened a new allocation, first restore the pinned Lean path from Step 1. You can reproduce the split exclusion files on CPU from the pinned checkout:

```bash
python3 freeze_train_splits.py \
  --train repo/data/exp031_splits_v4/train.jsonl.gz \
  --dev repo/data/exp031_splits_v4/dev.jsonl \
  --test repo/data/exp031_splits_v4/test_pool.jsonl \
  --output split-review-replay
cmp frozen-splits-20261201/excluded_ids.json split-review-replay/excluded_ids.json
```

`cmp` prints nothing when the files match. All six regenerated split artifacts matched the saved copies byte for byte when we checked them.

Next, try a small run before reserving time for the whole experiment. The builder checks a 64-problem sample and writes a new pair of files in `review-smoke/data`. Fine-tuning uses the GPU. These commands assume you've staged the inputs from Step 1 and are in an authorized GPU allocation.

```bash
python_bin="${LEAN_PROJECT_VENV:-$HOME/.venvs/lean-prover-b200}/bin/python"
"$python_bin" -u build_full_traces.py --repo "$PWD/repo" --lean "$(command -v lean)" \
  --repl "$PWD/repl-v4.10.0-rc1/.lake/build/bin/repl" --mathlib "$PWD/mathlib4" \
  --model "$PWD/student-qwen05b-7ae5576" --splits "$PWD/frozen-splits-20261201" \
  --output "$PWD/review-smoke/data" --workers 4 --limit 64
SFT_TRAIN_ONLY=1 bash train_full_sft.sh "$PWD/review-smoke/data" "$PWD/review-smoke/student"
```

### Step 3 · Run full TRAIN and DEV

From Slurm Guard, submit `sbatch full_train.slurm` in the experiment directory. `sbatch` queues a job, and `squeue` shows its status. The full training script builds the complete trace data with four CPU workers, starts from the original checkpoint, and saves the milestones. It evaluates the final checkpoint first. The original job's 25% checkpoint evaluation stopped after a Lean timeout, and its 50% and 75% DEV comparisons were still pending. All four weights were saved. [Full job script](full_train.slurm) · [Training launcher](train_full_sft.sh) · [Checkpoint list](full-train/student/checkpoints.tsv)

Check that your inputs and generated train files match the [build record](full-train/data/manifest.json). A SHA-256 file hash is a short fingerprint of the file's bytes.

```bash
sha256sum repo/data/exp031_splits_v4/train.jsonl.gz \
  full-train/data/sft_train.jsonl full-train/data/sft_val.jsonl
```

Look at the fixed DEV list, `dev-comparison/panel.json`, before comparing the numbers. Saving the checkpoint, data hashes, environment versions, and per-problem attempts gives a reviewer enough context to check whether a later run used the same setup.

### Step 4 · Evaluate the final checkpoint on TEST

Once the final weights exist and the GPU slot is free, submit `sbatch protected_test.slurm`. That job evaluates the original exported TEST statements and writes a folder named `protected-test-<job-id>/`. The setup recovery job uses the frozen job 2303 panel and summary plus the supplied context plan. In our staged directory, the command was `sbatch retry_test_setup.slurm`. It defaults to the preserved job 2303 panel and supplied context plan. [Original TEST job](protected_test.slurm) · [Recovery job](retry_test_setup.slurm)

For an independent recreation, let the original TEST job finish first. Download the three pinned source files using the cluster's approved method. The planner matches a source theorem to the exact theorem text and records the source hash, original panel hash, and the IDs it can rerun.

```bash
mkdir -p context-sources
curl -fL https://huggingface.co/datasets/SphereLab/FormalMATH-All/resolve/8eea2550/FormalMATH_all.json \
  -o context-sources/FormalMATH_all.json
curl -fL https://huggingface.co/datasets/deepseek-ai/DeepSeek-ProverBench/resolve/3b9f0670/proverbench.jsonl \
  -o context-sources/proverbench.jsonl
curl -fL https://codeload.github.com/trishullab/PutnamBench/tar.gz/a635813f \
  -o context-sources/putnambench.tar.gz

# Replace 2303 with the job ID of your completed original TEST run.
original="$PWD/protected-test-2303"
python3 prepare_test_setup_contexts.py --repo "$PWD/repo" --original "$original" \
  --formalmath context-sources/FormalMATH_all.json \
  --proverbench context-sources/proverbench.jsonl \
  --putnambench context-sources/putnambench.tar.gz \
  --output "$PWD/recreated-test-contexts.json"

# Run this from the project directory inside a fresh, authorized GPU allocation.
bash retry_test_setup.slurm "$original" "$PWD/recreated-test-contexts.json"
```

The planner regenerated all 581 recovery entries and 29 exclusions from the original files byte for byte. [Context planner](prepare_test_setup_contexts.py) · [Frozen plan](protected_test_setup_contexts.json)

| File | What to read |
| --- | --- |
| `panel.json` | The exact problem IDs, statement versions, model path, and attempt settings. |
| `trained.jsonl` | One line per scorable attempt. You can inspect each move and Lean error. |
| `summary.json` | Scoring coverage, pass@1 and pass@4, root failures, and counts of move outcomes. The recovery summary also has `scores_with_original`. |
| `lean.log` | Low-level output from the Lean workers. |
| Slurm job log | Progress after each completed batch and details of any worker recovery. |

When comparing models, start with the same theorem list and attempt budgets, and record coverage for each. In this experiment both models were measured on the same DEV list. The protected TEST result evaluates the final checkpoint. The DEV improvement and the absolute TEST scores answer different questions.
