#!/bin/bash
# Fine-tune a pretrained CLIP on CC12M with one loss of the family (the protocol of the paper):
# 5 epochs, global batch 2,304, AdamW, learning rate 1e-5, 2,000 warmup steps, cosine decay.
#
#   TRAIN_DATA="/data/cc12m/cc12m-train-{0000..2175}.tar" LOSS=gsap SEED=1 bash scripts/finetune.sh
#
# LOSS      infonce | siglip | ces | msap | pnp-ds | pnp-dq | gpnp-ds | gpnp-dq | gsap
# TAU       temperature of the sigmoid losses, in cosine units (default: the best of our grid for each loss)
# ALPHA     exponent of PNP-Dq (default 4 for pnp-dq, 1 for gpnp-dq)
# NGPU      number of GPUs (default 8); the per-GPU batch is 2304 / NGPU
# PRECISION amp_bf16 (default, what our AMD MI250X runs used) or amp (fp16, as on NVIDIA in the paper)
# LAUNCH    how to start the NGPU processes (default: torchrun); see scripts/lumi for SLURM + srun
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TRAIN_DATA:?set TRAIN_DATA to the CC12M webdataset shards}"
LOSS=${LOSS:-gsap}; SEED=${SEED:-1}; ARCH=${ARCH:-ViT-B-32}; PRETRAINED=${PRETRAINED:-openai}
NGPU=${NGPU:-8}; GLOBAL_BATCH=${GLOBAL_BATCH:-2304}; PRECISION=${PRECISION:-amp_bf16}
TRAIN_SAMPLES=${TRAIN_SAMPLES:-10968539}; LOGS=${LOGS:-logs}

RANK="--gather-with-grad --sgap --sgap-drop 0.0 --sgap-chunk 64"          # the ranking-loss class, exact (no negative dropping)
SIG="$RANK --sgap-scale-mode raw --sgap-fp32-matmul"                      # sigmoid kernel on cosine similarities
case "$LOSS" in
  infonce) ARGS="--gather-with-grad" ;;
  siglip)  ARGS="--siglip --loss-dist-impl gather" ;;
  ces)     ARGS="$RANK --sgap-scale-mode learned --rank-kernel exp --rank-pos exclude --sgap-agg logmean" ;;
  msap)    ARGS="$SIG --sgap-per-query --sgap-agg ap --sgap-tau ${TAU:-1e-3}" ;;
  pnp-ds)  ARGS="$SIG --sgap-per-query --sgap-agg logmean --sgap-tau ${TAU:-1e-3}" ;;
  pnp-dq)  ARGS="$SIG --sgap-per-query --sgap-agg pow --sgap-gamma ${ALPHA:-4} --sgap-tau ${TAU:-1e-3}" ;;
  gpnp-ds) ARGS="$SIG --sgap-shard --rank-pos exclude --sgap-agg logmean --sgap-tau ${TAU:-1e-4}" ;;
  gpnp-dq) ARGS="$SIG --sgap-shard --rank-pos exclude --sgap-agg pow --sgap-gamma ${ALPHA:-1} --sgap-tau ${TAU:-1e-2}" ;;
  gsap)    ARGS="$SIG --sgap-shard --sgap-tau ${TAU:-1e-5}" ;;
  *) echo "unknown LOSS=$LOSS" >&2; exit 1 ;;
esac
NAME=${NAME:-"ft-${ARCH}-${PRETRAINED}-${LOSS}${TAU:+-tau$TAU}-seed${SEED}"}
VAL=""; [ -n "${IMAGENET_VAL:-}" ] && VAL="--imagenet-val $IMAGENET_VAL --zeroshot-frequency 1"

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
RUN=${LAUNCH:-torchrun --nproc_per_node $NGPU}; [ "${DRY:-0}" = 1 ] && RUN="echo $RUN"      # DRY=1 prints the command
$RUN -m open_clip_train.main \
  --dataset-type webdataset --train-data "$TRAIN_DATA" --train-num-samples "$TRAIN_SAMPLES" \
  --model "$ARCH" --pretrained "$PRETRAINED" \
  --batch-size $(( GLOBAL_BATCH / NGPU )) --epochs 5 --lr 1e-5 --lr-scheduler cosine --warmup 2000 --wd 0.2 \
  --beta1 0.9 --beta2 0.98 --eps 1e-6 --precision "$PRECISION" --workers 6 --seed "$SEED" \
  --save-frequency 1 --report-to tensorboard --logs "$LOGS" --name "$NAME" \
  $VAL $ARGS ${EXTRA:-}
