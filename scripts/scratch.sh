#!/bin/bash
# Train CLIP ViT-B/32 from scratch on CC12M: 32 epochs, global batch 2,304, AdamW, learning rate 1e-3,
# 10,000 warmup steps, cosine decay. Only the loss differs between runs.
#
#   TRAIN_DATA="/data/cc12m/cc12m-train-{0000..2175}.tar" LOSS=gsap-anneal SEED=1 bash scripts/scratch.sh
#
# LOSS   infonce | siglip | gsap (plain 1 - AP) | gsap-log (-log throughout) | gsap-anneal (-log -> 1 - AP)
# TAU    temperature in cosine units (default 0.02 for gsap, its best; 0.005 for gsap-log and gsap-anneal)
# WARMUP warmup steps (default 10000; the long-warmup gSAP row uses 20000)
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TRAIN_DATA:?set TRAIN_DATA to the CC12M webdataset shards}"
LOSS=${LOSS:-gsap-anneal}; SEED=${SEED:-1}; ARCH=${ARCH:-ViT-B-32}; EPOCHS=${EPOCHS:-32}
NGPU=${NGPU:-8}; GLOBAL_BATCH=${GLOBAL_BATCH:-2304}; PRECISION=${PRECISION:-amp_bf16}
TRAIN_SAMPLES=${TRAIN_SAMPLES:-10968539}; LR=${LR:-1e-3}; WARMUP=${WARMUP:-10000}; LOGS=${LOGS:-logs}

STEPS_PER_EPOCH=$(( TRAIN_SAMPLES / GLOBAL_BATCH ))                       # 4,760 on CC12M at 2,304
RAMP_START=$(( EPOCHS / 4 * STEPS_PER_EPOCH )); RAMP_END=$(( EPOCHS / 2 * STEPS_PER_EPOCH ))
SIG="--sgap --sgap-chunk 64 --sgap-shard --sgap-scale-mode raw"            # global ranking, sigmoid kernel on cosine similarities
case "$LOSS" in
  infonce)     ARGS="" ;;
  siglip)      ARGS="--siglip --loss-dist-impl gather" ;;
  gsap)        ARGS="$SIG --sgap-tau ${TAU:-0.02}" ;;
  gsap-log)    ARGS="$SIG --sgap-tau ${TAU:-0.005} --sgap-fp32-matmul --sgap-agg logmean" ;;
  gsap-anneal) ARGS="$SIG --sgap-tau ${TAU:-0.005} --sgap-fp32-matmul --sgap-agg boxcox --sgap-gamma 0 --sgap-gamma-ramp-start $RAMP_START --sgap-gamma-ramp-end $RAMP_END" ;;
  *) echo "unknown LOSS=$LOSS" >&2; exit 1 ;;
esac
NAME=${NAME:-"scratch-${ARCH}-${LOSS}-seed${SEED}"}
VAL=""; [ -n "${IMAGENET_VAL:-}" ] && VAL="--imagenet-val $IMAGENET_VAL --zeroshot-frequency 1"

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
RUN=${LAUNCH:-torchrun --nproc_per_node $NGPU}; [ "${DRY:-0}" = 1 ] && RUN="echo $RUN"      # DRY=1 prints the command
$RUN -m open_clip_train.main \
  --dataset-type webdataset --train-data "$TRAIN_DATA" --train-num-samples "$TRAIN_SAMPLES" \
  --model "$ARCH" --batch-size $(( GLOBAL_BATCH / NGPU )) --epochs "$EPOCHS" \
  --lr "$LR" --warmup "$WARMUP" --wd 0.2 --beta1 0.9 --beta2 0.98 --eps 1e-6 \
  --precision "$PRECISION" --grad-clip-norm 1.0 --workers 6 --seed "$SEED" --gather-with-grad \
  --save-frequency 1 --report-to tensorboard --logs "$LOGS" --name "$NAME" \
  $VAL $ARGS ${EXTRA:-}
