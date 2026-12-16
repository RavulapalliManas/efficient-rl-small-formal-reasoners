# Terminal-reward GRPO results

All three models attempted the same 96 DEV theorems.

| Qwen2.5-0.5B checkpoint | Pass@1 | Pass@4 |
| --- | ---: | ---: |
| Original SFT | 20/96 (20.83%) | 31/96 (32.29%) |
| REINFORCE (leave-one-out) | 18/96 (18.75%) | 28/96 (29.17%) |
| GRPO | 15/96 (15.62%) | 26/96 (27.08%) |

![Whole-proof DEV scores and TRAIN completions](results.svg)

| Round | TRAIN phase | States | REINFORCE completions | GRPO completions | GRPO mixed groups | GRPO updates |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | late_prefix | 32 | 29 | 29 | 8 | 2 |
| 2 | late_prefix | 32 | 14 | 14 | 8 | 2 |
| 3 | short_prefix | 32 | 10 | 9 | 4 | 2 |
| 4 | short_prefix | 32 | 11 | 11 | 9 | 2 |
| 5 | theorem_start | 31 | 14 | 13 | 8 | 2 |
| 6 | theorem_start | 32 | 14 | 16 | 7 | 2 |
| 7 | theorem_start | 31 | 6 | 8 | 6 | 2 |
| 8 | theorem_start | 32 | 5 | 6 | 4 | 2 |
