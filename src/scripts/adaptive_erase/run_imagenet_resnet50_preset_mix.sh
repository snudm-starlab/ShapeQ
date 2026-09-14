#!/usr/bin/env bash
# Frozen ImageNet ResNet-50 recipe that produced the 5,120-image preset mix.
# Each preset generates 1,024 balanced images; PRESETS can select a subset.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMON_SCRIPT="${SCRIPT_DIR}/run_adaptive_gen.sh"
PRESETS_CSV="${PRESETS:-1,2,4,5,6}"
IMAGES_PER_PRESET="${IMAGES_PER_PRESET:-1024}"
GEN_BATCH="${GEN_BATCH:-64}"
GEN_SEED="${GEN_SEED:-0}"
OUT_ROOT="${OUT_ROOT:-./outputs/adaptive_erase/resnet50_preset_mix}"
IFS=',' read -r -a PRESET_LIST <<< "${PRESETS_CSV}"

echo "ResNet-50 frozen preset mix: presets=${PRESETS_CSV}, images/preset=${IMAGES_PER_PRESET}"

for preset in "${PRESET_LIST[@]}"; do
    # Use STRUCTURAL_PRESET=0 and spell out the historical preset values here.
    # This keeps the ResNet-50 recipe frozen if the common preset definitions
    # are later tuned for ResNet-18.
    preset_env=(
        STRUCTURAL_PRESET=0
        L_EDGE=0 SOFT_CAM_EDGE=0
        L_SHAPE=0.05 SHAPE_START_CONF=0.3
        SHAPE_MIN_STAGE=0 SHAPE_WARMUP_ITERS=0
        SHAPE_RAMP_ITERS=300 SHAPE_RAMP_ONCE=1
        L_ERASE=0.05 ERASE_LOSS_MODE=target_margin
        ERASE_MARGIN=1.0 ERASE_RATIO=0.15 ERASE_K_MAX=2
        ERASE_MIN_STAGE=0 ERASE_EVERY=2
        CAM_AREA_WARMUP_ITERS=100 CAM_AREA_RAMP_ITERS=400
    )
    case "${preset}" in
        1)
            preset_env+=(
                PATCH=16 SHAPE_LOSS_MODE=target_margin SHAPE_MARGIN=0.5
            )
            ;;
        2)
            preset_env+=(
                PATCH=56 SHAPE_LOSS_MODE=cam_relative_margin SHAPE_MARGIN=1.0
                SHAPE_CAM_MASS=0.7 SHAPE_CAM_MIN_PATCHES=3
                SHAPE_CAM_MAX_PATCHES=8
            )
            ;;
        4)
            preset_env+=(
                SHAPE_LOSS_MODE=multiscale_lowpass_margin SHAPE_MARGIN=1.0
                SHAPE_LOWPASS_SIZES=28,40,56
            )
            ;;
        5)
            preset_env+=(
                SHAPE_LOSS_MODE=composition_margin SHAPE_GRID_SIZE=6
                SHAPE_PART_GAP=1.0 SHAPE_BROKEN_GAP=1.0 L_ERASE=0
            )
            ;;
        6)
            preset_env=(
                STRUCTURAL_PRESET=0
                L_EDGE=0 SOFT_CAM_EDGE=0 L_SHAPE=0 L_ERASE=0 L_CAM=0
                L_CAM_AREA=0.5 L_CAM_COMPACT=0.1
                CAM_AREA_MIN_STAGE=1 CAM_AREA_WARMUP_ITERS=100
                CAM_AREA_START_MIN=0.10 CAM_AREA_START_MAX=0.15
                CAM_AREA_RAMP_ITERS=0 CAM_AREA_TARGET_RAMP_ITERS=1500
                CAM_PHASE_AUTO_STOP=1 CAM_PHASE_STOP_MIN_STAGE=-1
                CAM_PHASE_LCC_RATIO=0.80
                STAGE3_PEAK_METRICS=1 STAGE3_RESIDUAL_METRICS=1
                USE_CAM_ANCHOR_GRID=0
            )
            ;;
        *)
            echo "PRESETS must contain only 1,2,4,5,6; got '${preset}'." >&2
            exit 2
            ;;
    esac

    env \
        DATASET=imagenet MODEL=resnet50 TEACHER_CHECKPOINT= \
        TARGET_CLASS=-1 BALANCED_LABELS=1 \
        BATCH="${GEN_BATCH}" TOTAL="${IMAGES_PER_PRESET}" SEED="${GEN_SEED}" \
        GPU="${GPU:-0}" \
        STAGES_RES=84,140,224 STAGES_ITERS=2500,2500,3500 LR=0.02 \
        BN_PATIENCE=0 STAGE_TRANSITION_NOISE=0.02 \
        L_ONEHOT=0.3 L_BN=1.0 L_TV=0.3 L_L2=0.5 \
        L_CAM_AREA=0.5 CAM_AREA_MIN=0.30 CAM_AREA_MAX=0.40 \
        L_CAM_COMPACT=0.1 \
        L_CROP_CONSISTENCY=0 \
        NO_SHAPE_CONTROL=0 \
        OUT="${OUT_ROOT}/preset${preset}_seed${GEN_SEED}" \
        "${preset_env[@]}" \
        bash "${COMMON_SCRIPT}"
done

