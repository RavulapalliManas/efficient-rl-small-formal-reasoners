# Exp 5 · Terminal-reward GRPO

Compare GRPO with terminal-only REINFORCE using the same original Qwen2.5-0.5B SFT checkpoint, the saved Exp 4 TRAIN curriculum, and the same Lean evaluation. The GRPO arm continues the [Exp 2 SFT checkpoint](../exp2/README.md). The REINFORCE control is from [Exp 4](../exp4/README.md).

| Model | Training | DEV pass@1 | DEV pass@4 |
| --- | --- | ---: | ---: |
| Original SFT | Frozen Exp 2 control | 20/96 (20.83%) | 31/96 (32.29%) |
| REINFORCE with leave-one-out | Terminal proof reward | 18/96 (18.75%) | 28/96 (29.17%) |
| GRPO | Terminal proof reward | 15/96 (15.62%) | 26/96 (27.08%) |

The [saved curriculum](../exp4/curriculum-2397/inputs.json) has 256 distinct theorems from frozen TRAIN, with 64 later proof starts, 64 short prefixes, and 128 theorem starts. Both arms exclude the same two earlier Lean timeouts, leaving 254 states. Each arm samples four attempts per state. Only a complete Lean-verified proof earns a reward. No teacher is used.

GRPO normalizes rewards within the group and uses clipped token probability ratios with a penalty for drifting from SFT. It makes two optimizer passes per informative batch. The REINFORCE control used one. The comparison matches rollout budgets. Evaluation uses the same 96 DEV theorems and saved SFT and REINFORCE attempts with matched settings.

| File | Purpose |
| --- | --- |
| [grpo_curriculum.py](grpo_curriculum.py) | Runs the curriculum, checks proofs, and saves per-round GRPO checkpoints and metrics. |
| [grpo.slurm](grpo.slurm) | B200 launcher. Submit with `sbatch grpo.slurm` from this folder. |
| [Shared Lean curriculum and evaluator](../exp4/rl_curriculum.py) | The same rollout code used in Exp 4. |
| [Shared DEV evaluator](../exp4/evaluate_dev.py) | Whole-proof evaluation and verification of the two saved controls. |
| [Shared report generator](../exp4/revised_report.py) | DEV results table and TRAIN/DEV graph. |

**Status.** B200 job 2426 completed training and DEV evaluation. All eight checkpoints were saved under `grpo-2426/round-*/`. I recounted the 384 saved attempts per model. GRPO solved three fewer theorems on the first try and two fewer within four tries than the matched REINFORCE control. SFT led both metrics.

![GRPO, REINFORCE and SFT results on the same 96 DEV theorems](grpo-2426/results.png)

[Full results and training table](grpo-2426/results.md) · [DEV summary](grpo-2426/dev-2426/summary.json) · [Experiment index](../README.md)
