#!/bin/bash
# Zero-shot retrieval (gAP, mAP, Recall@k) and classification of one checkpoint with CLIP_benchmark.
# Needs clip_benchmark 1.6.2 with eval/clip_benchmark_gap.patch applied (see the README).
#
#   CKPT=logs/ft-ViT-B-32-openai-gsap-seed1/checkpoints/epoch_5.pt DATA_ROOT=/data/clip_benchmark bash scripts/eval.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CKPT:?set CKPT to a checkpoint}" "${DATA_ROOT:?set DATA_ROOT to the folder with the webdataset test sets}"
ARCH=${ARCH:-ViT-B-32}; DATASETS=${DATASETS:-eval/datasets_finetune.txt}
RUN=$(basename "$(dirname "$(dirname "$CKPT")")"); EPOCH=$(basename "$CKPT" .pt)
OUT=${OUT:-results/${RUN}_${EPOCH}}; mkdir -p "$OUT"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
clip_benchmark eval \
  --pretrained_model "${ARCH},${CKPT}" \
  --dataset "$DATASETS" \
  --dataset_root "${DATA_ROOT}/{dataset_cleaned}" \
  --output "${OUT}/benchmark_{dataset}_{pretrained}_{model}_{language}_{task}.json" \
  --recall_k 1 5 10 --num_workers ${WORKERS:-4} --skip_existing
