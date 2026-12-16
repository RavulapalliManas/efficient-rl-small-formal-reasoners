# Exp 3 · Does next-move SFT help Qwen3.5?

We compare the official raw **Qwen3.5-0.8B-Base** weights before and after our Lean fine-tuning. Both arms start from the same pinned revision, `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. We use text only. The model keeps its original vision encoder weights. [Official checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68)

## Files for peer review

Read the paired [DEV summary](run-2313/dev/summary.json), [exact 96-problem panel](run-2313/dev/panel.json), [Base attempts](run-2313/dev/base.jsonl), and [SFT attempts](run-2313/dev/trained.jsonl). Compare the [training input hashes](run-2313/student/inputs.json) with [Exp 2's build manifest](../exp2/full-train/data/manifest.json). The [training record](run-2313/student/run.json) gives the retained row counts, loss history, and runtime. The [resolved environment](run-2313/requirements-resolved.txt) and [B200 smoke log](exp3-fast-smoke-2310.log) record the software and kernels that ran.

From the extracted review folder, run `python3 abhinav/verify_scores.py` to reproduce the four DEV scores across the two experiments and the combined Exp 2 TEST scores. [Score checker](../verify_scores.py)

## What stays fixed between the two arms

- The same 96 DEV problem statements and Lean runtime as Exp 2.
- Four independent attempts per theorem, 16 turns per attempt, up to 128 generated tokens per move, and 512 generated tokens total.
- The same Qwen3.5 tokenizer and chat template with thinking disabled. Generation batches contain up to 16 attempts to fit GPU memory. Both arms use the same sampling settings and fresh Lean replay with an axiom check.
- The same two reported measures. Pass@1 counts a verified complete proof in slot 1. Pass@4 counts one in any of the four slots.

The raw base may struggle with the required Lean output format. We will report format errors and moves that changed the goal beside full-proof scores. Both can explain where gains come from. Neither adds to pass@1 or pass@4. We will keep the checkpoints so pass@8 can be tested separately.

## What the training arm changes

The model sees the verified fit examples and loss-check rows from Exp 2. We tokenize the original prompt and next move with the Qwen3.5 tokenizer and record how many rows fit its limits. Loss is computed only on the answer. The run first checks two updates on long rows, then reloads the original weights and trains on the usable fit rows for one epoch. It saves milestone weights and a final checkpoint.

This comparison estimates the effect of our SFT on **this** Qwen3.5 checkpoint. The comparison with the earlier Qwen2.5 results also changes model family, model size, and starting weights.

## Run and check

From this folder in B200 Slurm Guard, submit `sbatch run_exp3.slurm` once the student GPU slot is available. The script uses its own Python environment and reuses the verified data, fixed DEV panel, and Lean runtime from [Exp 2](../exp2/README.md).

The run writes `run-<job-id>/student/run.json` with training loss, row counts, file hashes, and peak GPU memory. It saves the model under `student/final/` and, for runs using the updated trainer, milestone checkpoints under `student/milestones/`. The evaluation writes the paired scores in `dev/summary.json` and individual tries in `dev/base.jsonl` and `dev/trained.jsonl`. Job **2309** was cancelled before its first checkpoint. Job **2311** hit the project quota while its training preflight was saving. Job **2313** restarts the accelerated run with node-local training storage. Its Slurm output is `exp3-fast-2313.log`. The job completed both the training run and paired DEV evaluation.

[Training code](train_qwen35.py) · [DEV evaluator](evaluate_dev.py) · [Slurm job](run_exp3.slurm)

## Fast attention and restart checkpoints

Job 2309 fell back to the PyTorch implementations of Qwen3.5's gated delta-rule attention and causal convolution. It has a 12-hour allocation. At about six seconds per optimizer update, the scheduled 14,856 updates alone need about 25 hours. The original job only saves model weights at milestone checkpoints. Those weights can start a new fine-tune, while continuing the original optimizer schedule requires optimizer, learning-rate scheduler, and random-number state as well.

The fast-kernel smoke job uses a separate Python environment. It reuses the original Torch 2.8 CUDA 12.8 stack and installs the staged, checksummed kernels without network access. Submit `sbatch smoke_fast_attention.slurm` from this directory once a student GPU slice is free. The check requires all four optimized functions and runs a forward pass, backward pass, optimizer update, and generated tokens on the B200. The first update can include kernel compilation. Smoke job **2310** passed the forward pass, backward pass, optimizer, and cached text generation. The second and third updates took 1.36 and 1.17 seconds, and peak GPU memory was 14.41 GiB. The accelerated restart uses [run_exp3_fast.slurm](run_exp3_fast.slurm) and keeps the same experiments and data settings. [Smoke job](smoke_fast_attention.slurm) · [Smoke code](fast-support/verify_fast_attention.py)

For future runs, the updated trainer writes two rotating full-state checkpoints at 500-update intervals. The 25%, 50%, and 75% model weights are kept separately under `student/milestones/` for later evaluation. To resume in an authorized allocation, set `EXP3_RESUME_CHECKPOINT` to a complete checkpoint from the same run and call `bash run_exp3.slurm` from this directory. Use `EXP3_USE_FAST=1` in the same environment if that run was started with the verified fast kernels.

On the B200 the project filesystem has a 100 GB user quota. Job 2313 runs the two-update preflight without saving its weights, then stores training and optimizer checkpoints in a private directory on the compute node. The project copy of `run-2313/checkpoint-location.txt` records that directory. Those checkpoints can be used for resume while the files are still there. Node cleanup can remove them. When training finishes, the launcher exports the final model in BF16 and copies training metrics into the project folder. The DEV evaluator can use the node-local final model if the quota prevents export.


## Results from job 2313

The full run finished in **5 hours 28 minutes**, including about **5 hours 5 minutes** of training and **21 minutes** of DEV evaluation. Training completed **14,856 updates** at **1.23 seconds per update on average**, about five times faster than the original fallback run. It used 118,842 fit rows and 1,163 held-out rows after re-tokenizing. The final held-out loss was **0.178**. [Training record](run-2313/student/run.json)

| Model | Pass@1 | Pass@4 | Problems with a goal-changing move |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B Base | 0/96 (0.00%) | 0/96 (0.00%) | 0/96 |
| Qwen3.5-0.8B after SFT | 21/96 (21.88%) | 35/96 (36.46%) | 92/96 |

All 96 theorems were scorable for both models. SFT solved 35 theorems within four tries where the raw base solved none. The final checkpoint is exported under `run-2313/student/final/` on the B200. This experiment evaluated DEV. [DEV summary](run-2313/dev/summary.json) · [Base attempts](run-2313/dev/base.jsonl) · [SFT attempts](run-2313/dev/trained.jsonl)

## Recreate the fast environment

The full B200 run uses the pinned model, verified data files, DEV panel, and Lean paths recorded above and in the [Exp 2 tutorial](../exp2/README.md). The review bundle includes the kernel hashes. To stage the packages for an independent run, execute the following in an approved Linux Bash allocation from `abhinav/exp3`. If you already have the original Exp 3 Python environment and the verified wheel files, start with the smoke job.

```bash
base="$HOME/.venvs/lean-prover-exp3-qwen35"
python3 -m venv "$base"
"$base/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
"$base/bin/python" -m pip install 'transformers==5.3.0' 'accelerate==1.16.0'

mkdir -p fast-support/wheels
"$base/bin/python" -m pip download --no-deps --only-binary=:all: \
  --dest fast-support/wheels 'fla-core==0.4.2' 'flash-linear-attention==0.4.2' 'einops==0.8.1'
"$base/bin/python" -m pip download --no-deps --only-binary=:all: \
  --platform manylinux2014_x86_64 --python-version 3.12 --dest fast-support/wheels 'ninja==1.11.1.4'
curl -fL 'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.2.post1/causal_conv1d-1.6.2.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl' \
  -o 'fast-support/wheels/causal_conv1d-1.6.2.post1+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
(cd fast-support/wheels && sha256sum -c SHA256SUMS)
```

From Slurm Guard, submit `sbatch smoke_fast_attention.slurm`. Once it passes, submit `sbatch run_exp3_fast.slurm`. The full launcher downloads the pinned base weights if they have not been staged. [Wheel hashes](fast-support/wheels/SHA256SUMS)
