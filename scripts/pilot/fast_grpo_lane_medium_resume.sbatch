#!/bin/bash
#SBATCH --job-name=rl-lane-medium-resume
#SBATCH --partition=gpu-medium
#SBATCH --account=phd
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

# EXP-034 lane check, registered in docs/EXPERIMENTS.md. Second job: resume and finish the run.
exec bash ~/projects/rl-course/kimina-dev-v1/fast_grpo_job.sh fast-grpo-v2 fast_grpo_lane_medium --resume
