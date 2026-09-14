#!/usr/bin/env bash
# ResNet-18 experiment: preserve the 1/2/4/5/6 diversity mix and add only
# QAT-like crop consistency. PRESETS can select a subset for an A/B pilot.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMON_SCRIPT="${SCRIPT_DIR}/run_adaptive_gen.sh"
PRESETS_CSV="${PRESETS:-1,2,4,5,6}"
IMAGES_PER_PRESET="${IMAGES_PER_PRESET:-1024}"
GEN_BATCH="${GEN_BATCH:-64}"
GEN_SEED="${GEN_SEED:-0}"
OUT_ROOT="${OUT_ROOT:-./outputs/adaptive_erase/resnet18_crop_preset_mix}"
IFS=',' read -r -a PRESET_LIST <<< "${PRESETS_CSV}"

echo "ResNet-18 crop preset mix: presets=${PRESETS_CSV}, images/preset=${IMAGES_PER_PRESET}"

for preset in "${PRESET_LIST[@]}"; do
    case "${preset}" in
        1|2|4|5|6) ;;
        *)
            echo "PRESETS must contain only 1,2,4,5,6; got '${preset}'." >&2
            exit 2
            ;;
    esac

    env \
        DATASET=imagenet MODEL=resnet18 \
        TARGET_CLASS=-1 BALANCED_LABELS=1 \
        BATCH="${GEN_BATCH}" TOTAL="${IMAGES_PER_PRESET}" SEED="${GEN_SEED}" \
        GPU="${GPU:-0}" STRUCTURAL_PRESET="${preset}" \
        L_CROP_CONSISTENCY="${L_CROP_CONSISTENCY:-0.05}" \
        CROP_CONSISTENCY_MIN_STAGE="${CROP_CONSISTENCY_MIN_STAGE:-1}" \
        CROP_CONSISTENCY_WARMUP_ITERS="${CROP_CONSISTENCY_WARMUP_ITERS:-250}" \
        CROP_CONSISTENCY_RAMP_ITERS="${CROP_CONSISTENCY_RAMP_ITERS:-500}" \
        CROP_CONSISTENCY_EVERY="${CROP_CONSISTENCY_EVERY:-2}" \
        CROP_CONSISTENCY_SCALE_MIN="${CROP_CONSISTENCY_SCALE_MIN:-0.5}" \
        CROP_CONSISTENCY_SCALE_MAX="${CROP_CONSISTENCY_SCALE_MAX:-1.0}" \
        CROP_CONSISTENCY_TEMPERATURE="${CROP_CONSISTENCY_TEMPERATURE:-1.0}" \
        CROP_CONSISTENCY_START_CONF="${CROP_CONSISTENCY_START_CONF:-0.3}" \
        OUT="${OUT_ROOT}/preset${preset}_seed${GEN_SEED}" \
        bash "${COMMON_SCRIPT}"
done

