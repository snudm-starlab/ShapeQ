#!/usr/bin/env bash
# Fixed-blob low-resolution bottleneck diagnostic.
#
# Stage 0 creates and locks the CAM blob at latent resolution 28. Stage 1
# continues at the same latent resolution, so no 140/224-scale foreground
# degrees of freedom are introduced. Erasing and post-hoc BN refinement are
# deliberately disabled to isolate that single failure mode.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL="${MODEL:-resnet50}"
export TARGET_CLASS="${TARGET_CLASS:--1}"
export BATCH="${BATCH:-16}"
export TOTAL="${TOTAL:-5120}"
export BALANCED_LABELS="${BALANCED_LABELS:-1}"
export BATCH_START="${BATCH_START:-0}"
export BATCH_END="${BATCH_END:-1}"
export SEED="${SEED:-0}"

# Essential controls for this diagnostic. Keep these fixed for the first run.
export STRUCTURAL_PRESET=0
export STAGES_RES=28,28
export STAGES_ITERS="${STAGES_ITERS:-2500,2500}"
export STAGE_TRANSITION_NOISE=0
export ALLOW_FINAL_LATENT_UPSAMPLE=1
export L_ERASE=0
export BLOB_BN_REFINE_ITERS=0

# Preserve the fixed-blob recipe apart from resolution and erasing.
export L_EDGE=0
export SOFT_CAM_EDGE=0
export L_SHAPE=0
export USE_BLOB_FOREGROUND=1
export BLOB_LOCK_STAGE=0
export BLOB_THRESHOLD="${BLOB_THRESHOLD:-0.35}"
export BLOB_TEMPERATURE="${BLOB_TEMPERATURE:-0.10}"
export BLOB_DILATION="${BLOB_DILATION:-15}"
export BLOB_OUTSIDE_GRAD_SCALE="${BLOB_OUTSIDE_GRAD_SCALE:-0.10}"
export BLOB_BACKGROUND_AMPLITUDE="${BLOB_BACKGROUND_AMPLITUDE:-0.10}"
export BLOB_BACKGROUND_GRID="${BLOB_BACKGROUND_GRID:-7}"
export BLOB_BACKGROUND_MODE="${BLOB_BACKGROUND_MODE:-fixed}"
export CAM_AREA_WARMUP_ITERS="${CAM_AREA_WARMUP_ITERS:-100}"
export CAM_AREA_RAMP_ITERS="${CAM_AREA_RAMP_ITERS:-400}"

export OUT="${OUT:-./outputs/${MODEL}_blob_coarse28_mixed16_seed${SEED}}"

exec "${SCRIPT_DIR}/run_adaptive_gen.sh"
