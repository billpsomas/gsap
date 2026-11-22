#!/bin/bash
# Runs once per GPU die under srun, inside the container, and then calls the usual script with one process.
set -euo pipefail
export HIP_VISIBLE_DEVICES=$SLURM_LOCALID; unset ROCR_VISIBLE_DEVICES      # one die per task; ROCR_VISIBLE_DEVICES breaks torch.manual_seed
export LOCAL_RANK=0 RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS
export MIOPEN_USER_DB_PATH="/tmp/$(whoami)-miopen-$SLURM_JOB_ID-$SLURM_NODEID"   # MIOpen cannot keep its kernel database on Lustre
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH; mkdir -p "$MIOPEN_USER_DB_PATH"
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3 NCCL_NET_GDR_LEVEL=3 TOKENIZERS_PARALLELISM=false
export NGPU=$SLURM_NTASKS LAUNCH="$PYTHON"
exec bash "scripts/$1.sh"
