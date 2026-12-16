# Exp 6 · Do generated thoughts help with the next Lean move?

B200 job **2429** is a frozen-model diagnostic inspired by [NVIDIA RLP](https://arxiv.org/html/2510.01265v2#S2). The original Exp 2 Qwen2.5-0.5B SFT checkpoint generates the thoughts and proof moves. This pilot scores the signal before any weight updates.

We take one proof state from each of 64 distinct TRAIN theorems in the existing fitting export. A state contains the theorem, the proof prefix and Lean's open goals. The saved reference tactic is used only for scoring, after the model generates its thought. The first prompt check (job 2428) produced tactic-like text for all 64 states. Those logs are preserved. Job 2429 uses two short prose examples and starts the model answer with `Idea:`. Manual inspection still finds many formulas, Lean fragments and bare numbers. Its simple code flag misses examples such as `1. simp [h₀] at *`. Treat the run as a diagnostic of generated scratchpad text, and inspect the raw thoughts before making any claim about prose planning.

| Arm | Input when choosing the first proof move |
| --- | --- |
| No thought | Lean state and proof prefix. |
| Generated thought | The same state and a short thought generated for that state. |
| Shuffled thought | The same state and a thought from a different TRAIN theorem selected by adjacent length rank. |

The reward is the sum of the reference tactic's token log-probabilities with a thought minus the sum without one. Both passes score exactly the same target tokens. The model also generates four independent proof attempts per arm, with the existing Lean checker, up to five moves and 512 generated tokens per attempt. The thought is supplied at the opening move. We record first-move acceptance and full proof pass@1 and pass@4. The report also separates nonempty thoughts that pass a simple prose check and do not spell out the reference tactic verbatim.

| Output | Contents |
| --- | --- |
| `rlp-2429.log` | B200 progress. |
| `rlp-2429/inputs.json` | Exact theorem states, reference tactics, and SFT checkpoint digest. |
| `rlp-2429/thoughts.jsonl` | Actual thought-generation prompts and sampled thoughts. |
| `rlp-2429/attempts.jsonl` | Reference scores, rewards, shuffled donor IDs and verified outcomes. |
| `rlp-2429/summary.json` | Final paired counts, mean and median rewards, and Lean proof outcomes by arm. |

Run [rlp.slurm](rlp.slurm) from this directory. It calls [rlp_pilot.py](rlp_pilot.py). Check the Lean outcomes alongside the reward before deciding whether to train a new checkpoint. DEV and protected TEST are outside this pilot.

[Experiment index](../README.md)

## Results

Job 2429 finished in **23m 03s**. All 64 TRAIN states had four checked attempts in each arm. Results were recounted from the saved attempts.

| Arm | Mean hidden-tactic reward | Lean-accepted first moves | Complete proof pass@1 | Complete proof pass@4 |
| --- | ---: | ---: | ---: | ---: |
| No thought | 0.00 | 185/256 | 45/64 | 51/64 |
| Generated thought | +0.81 | 165/256 | 42/64 | 48/64 |
| Shuffled thought | +0.86 | 173/256 | 41/64 | 51/64 |

Generated thoughts lifted the reference-tactic score, but the shuffled control lifted it slightly more. Relative to no thought, generated thoughts led to fewer accepted opening moves and fewer completed proofs. The experiment evaluates short continuations from selected TRAIN states with frozen weights. These results give no reason to train on the raw prediction reward yet. A better diagnostic would compare relevant and irrelevant prose under the same prompt format and use Lean-verified completion as the acceptance criterion.
