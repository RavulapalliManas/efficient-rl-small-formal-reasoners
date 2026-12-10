#!/bin/bash
#SBATCH --job-name=rl-lane-small
#SBATCH --partition=gpu-small
#SBATCH --account=student
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:nvidia_b200_1g.23gb:1
#SBATCH --output=projects/rl-course/kimina-dev-v1/run-%j.out
#SBATCH --error=projects/rl-course/kimina-dev-v1/run-%j.err

# EXP-034 lane check, registered in docs/EXPERIMENTS.md. One job, 4 steps.
exec bash ~/projects/rl-course/kimina-dev-v1/fast_grpo_job.sh fast-grpo-v2 fast_grpo_lane_small
