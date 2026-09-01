#!/usr/bin/env bash
# ResNet50 blob foreground + background-only BN refinement diagnostic.
#
# TOTAL=5120 label schedule을 그대로 만든 뒤 global batch 0 하나만
# 실행하므로, 64장이 ImageNet class 전체에서 섞인 배치가 된다.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL="${MODEL:-resnet50}"
export TARGET_CLASS="${TARGET_CLASS:--1}"
export BATCH="${BATCH:-64}"
export TOTAL="${TOTAL:-5120}"
export BALANCED_LABELS="${BALANCED_LABELS:-1}"
export BATCH_START="${BATCH_START:-0}"
export BATCH_END="${BATCH_END:-1}"
export SEED="${SEED:-0}"
export STRUCTURAL_PRESET="${STRUCTURAL_PRESET:-3}"
export BLOB_BACKGROUND_MODE="${BLOB_BACKGROUND_MODE:-fixed}"

export BLOB_BN_REFINE_ITERS="${BLOB_BN_REFINE_ITERS:-1000}"
export BLOB_BN_REFINE_LR="${BLOB_BN_REFINE_LR:-0.01}"
export BLOB_BN_REFINE_TARGET="${BLOB_BN_REFINE_TARGET:-0.10}"
export BLOB_BN_REFINE_TARGET_PATIENCE="${BLOB_BN_REFINE_TARGET_PATIENCE:-20}"
export BLOB_BN_REFINE_TV="${BLOB_BN_REFINE_TV:-0.05}"
export BLOB_BN_REFINE_L2="${BLOB_BN_REFINE_L2:-0.05}"
export BLOB_BN_REFINE_CLASS_MARGIN="${BLOB_BN_REFINE_CLASS_MARGIN:-1.0}"
export BLOB_BN_REFINE_CLASS_WEIGHT="${BLOB_BN_REFINE_CLASS_WEIGHT:-1.0}"
export BLOB_BN_REFINE_MAX_AMPLITUDE="${BLOB_BN_REFINE_MAX_AMPLITUDE:-0.25}"

export OUT="${OUT:-./outputs/resnet50_blob_bn_refine_mixed64_seed${SEED}}"

exec "${SCRIPT_DIR}/run_adaptive_gen.sh"
