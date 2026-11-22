#!/bin/bash
#SBATCH --job-name=gsap
#SBATCH --account=project_XXXXXXXXX
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --time=48:00:00
#
# One LUMI-G node (4 AMD MI250X = 8 GPU dies, 288 pairs each = global batch 2,304), as in our runs.
#   sbatch --export=ALL,MODE=finetune,LOSS=gsap,SEED=1 scripts/lumi/train.slurm        (about 4 h)
#   sbatch --export=ALL,MODE=scratch,LOSS=gsap-anneal,SEED=1 scripts/lumi/train.slurm  (about 21 h)
# Set SIF to a PyTorch ROCm container, PYTHON to the interpreter inside it and TRAIN_DATA to the CC12M shards.
set -euo pipefail
: "${SIF:?container image}" "${PYTHON:?python inside the container}" "${TRAIN_DATA:?CC12M shards}"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1) MASTER_PORT=29511
# bind each task to the CPU cores attached to its GPU die
CPU_BIND="mask_cpu:0x00fe000000000000,0xfe00000000000000,0x0000000000fe0000,0x00000000fe000000"
CPU_BIND="$CPU_BIND,0x00000000000000fe,0x000000000000fe00,0x000000fe00000000,0x0000fe0000000000"
srun --cpu-bind="$CPU_BIND" singularity exec -B /pfs,/scratch,/projappl,/flash,/appl "$SIF" bash scripts/lumi/task.sh "${MODE:-finetune}"
