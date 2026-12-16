# Revised teacher reward results

All three models attempted the same 96 DEV theorems.

| Qwen2.5-0.5B checkpoint | Pass@1 | Pass@4 |
| --- | ---: | ---: |
| Original SFT | 20/96 (20.83%) | 31/96 (32.29%) |
| Terminal-only RL | 18/96 (18.75%) | 28/96 (29.17%) |
| Revised teacher RL | 17/96 (17.71%) | 33/96 (34.38%) |

![Whole-proof DEV scores and TRAIN completions](results.svg)

| Round | TRAIN phase | States | Terminal-only completed attempts | Revised teacher completed attempts | Teacher bonuses | Copies blocked |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | late_prefix | 32 | 29 | 29 | 46 | 1 |
| 2 | late_prefix | 32 | 14 | 14 | 57 | 2 |
| 3 | short_prefix | 32 | 10 | 9 | 54 | 0 |
| 4 | short_prefix | 32 | 11 | 11 | 54 | 0 |
| 5 | theorem_start | 31 | 14 | 13 | 43 | 1 |
| 6 | theorem_start | 32 | 14 | 11 | 55 | 0 |
| 7 | theorem_start | 31 | 6 | 7 | 56 | 0 |
| 8 | theorem_start | 32 | 5 | 6 | 73 | 4 |
