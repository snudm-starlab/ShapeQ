#!/usr/bin/env bash
# Run the ShapeQ synthesis recipe with environment variable overrides.
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

DATASET="${DATASET:-imagenet}"
case "${DATASET}" in
    imagenet)
        PROFILE_MODEL="resnet18"
        PROFILE_STAGES_RES="84,140,224"
        PROFILE_STAGES_ITERS="2500,2500,3500"
        PROFILE_LR="0.02"
        PROFILE_PATCH="16"
        PROFILE_FOREGROUND_PATCH="56"
        PROFILE_LOWPASS_SIZE="56"
        PROFILE_LOWPASS_SIZES="28,40,56"
        PROFILE_GRID_SIZE="6"
        PROFILE_SOFT_CAM_DILATION="15"
        PROFILE_BILATERAL_SIGMA_SPACE="75.0"
        PROFILE_EDGE_ENTROPY="8.7"
        ;;
    cifar10|cifar100)
        if [[ "$DATASET" == cifar10 ]]; then
            PROFILE_MODEL="resnet20_cifar10"
        else
            PROFILE_MODEL="resnet34_cifar100"
        fi
        PROFILE_STAGES_RES="12,20,32"
        PROFILE_STAGES_ITERS="1500,1500,2500"
        PROFILE_LR="0.01"
        PROFILE_PATCH="8"
        PROFILE_FOREGROUND_PATCH="8"
        PROFILE_LOWPASS_SIZE="16"
        PROFILE_LOWPASS_SIZES="8,12,16"
        PROFILE_GRID_SIZE="4"
        PROFILE_SOFT_CAM_DILATION="3"
        PROFILE_BILATERAL_SIGMA_SPACE="11.0"
        PROFILE_EDGE_ENTROPY="6.0"
        ;;
    *)
        echo "DATASET must be imagenet, cifar10, or cifar100." >&2
        exit 2
        ;;
esac
MODEL="${MODEL:-${PROFILE_MODEL}}"
TEACHER_CHECKPOINT="${TEACHER_CHECKPOINT:-}"
if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON_BIN="${PYTHON_BIN}"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    PYTHON_BIN="python3"
fi
TARGET_CLASS="${TARGET_CLASS:--1}"
BATCH="${BATCH:-320}"
TOTAL="${TOTAL:-640}"
BALANCED_LABELS="${BALANCED_LABELS:-1}"
SEED="${SEED:-0}"
GPU="${GPU:-0}"
STRUCTURAL_PRESET="${STRUCTURAL_PRESET:-0}"
NO_SHAPE_CONTROL="${NO_SHAPE_CONTROL:-0}"
BATCH_START="${BATCH_START:-}"
BATCH_END="${BATCH_END:-}"
SHARD_ID="${SHARD_ID:-}"
NUM_SHARDS="${NUM_SHARDS:-}"

STAGES_RES="${STAGES_RES:-${PROFILE_STAGES_RES}}"
STAGES_ITERS="${STAGES_ITERS:-${PROFILE_STAGES_ITERS}}"
LR="${LR:-${PROFILE_LR}}"
BN_PATIENCE="${BN_PATIENCE:-0}"
STAGE_TRANSITION_NOISE="${STAGE_TRANSITION_NOISE:-0.02}"

L_ONEHOT="${L_ONEHOT:-0.3}"; L_BN="${L_BN:-1.0}"; L_TV="${L_TV:-0.3}"
L_L2="${L_L2:-0.5}"; L_EDGE="${L_EDGE:-0.3}"; L_SHAPE="${L_SHAPE:-0}"
EDGE_MODE="${EDGE_MODE:-contour}"
EDGE_DIRECTION_W="${EDGE_DIRECTION_W:-1.0}"
EDGE_ISOLATION_W="${EDGE_ISOLATION_W:-0.5}"
EDGE_MULTISCALE_W="${EDGE_MULTISCALE_W:-0.5}"
SOFT_CAM_EDGE="${SOFT_CAM_EDGE:-1}"
SOFT_CAM_THRESHOLD="${SOFT_CAM_THRESHOLD:-0.35}"
SOFT_CAM_TEMPERATURE="${SOFT_CAM_TEMPERATURE:-0.12}"
SOFT_CAM_DILATION="${SOFT_CAM_DILATION:-${PROFILE_SOFT_CAM_DILATION}}"
SOFT_CAM_EMA="${SOFT_CAM_EMA:-0.8}"
EDGE_BG_WEIGHT="${EDGE_BG_WEIGHT:-0.0}"
EDGE_BG_MAX_RATIO="${EDGE_BG_MAX_RATIO:-0.65}"
L_CAM="${L_CAM:-0.0}"
E_CAM_MIN="${E_CAM_MIN:-2.5}"; E_CAM="${E_CAM:-3.0}"; E_EDGE="${E_EDGE:-${PROFILE_EDGE_ENTROPY}}"
CAM_ENTROPY_MIN_STAGE="${CAM_ENTROPY_MIN_STAGE:-1}"
CAM_ENTROPY_WARMUP_ITERS="${CAM_ENTROPY_WARMUP_ITERS:-300}"
CAM_ENTROPY_RAMP_ITERS="${CAM_ENTROPY_RAMP_ITERS:-500}"
L_CAM_AREA="${L_CAM_AREA:-0.5}"
CAM_AREA_MIN="${CAM_AREA_MIN:-0.30}"
CAM_AREA_MAX="${CAM_AREA_MAX:-0.40}"
CAM_AREA_START_MIN="${CAM_AREA_START_MIN:-${CAM_AREA_MIN}}"
CAM_AREA_START_MAX="${CAM_AREA_START_MAX:-${CAM_AREA_MAX}}"
CAM_AREA_THRESHOLD="${CAM_AREA_THRESHOLD:-0.5}"
CAM_AREA_TEMPERATURE="${CAM_AREA_TEMPERATURE:-0.1}"
CAM_AREA_MIN_STAGE="${CAM_AREA_MIN_STAGE:-0}"
CAM_AREA_WARMUP_ITERS="${CAM_AREA_WARMUP_ITERS:-500}"
CAM_AREA_RAMP_ITERS="${CAM_AREA_RAMP_ITERS:-1000}"
CAM_AREA_TARGET_RAMP_ITERS="${CAM_AREA_TARGET_RAMP_ITERS:-0}"
CAM_PHASE_AUTO_STOP="${CAM_PHASE_AUTO_STOP:-0}"
CAM_PHASE_STOP_MIN_STAGE="${CAM_PHASE_STOP_MIN_STAGE:--1}"
CAM_PHASE_STABILITY_WINDOW="${CAM_PHASE_STABILITY_WINDOW:-300}"
CAM_PHASE_AREA_LOSS_THRESHOLD="${CAM_PHASE_AREA_LOSS_THRESHOLD:-0.0005}"
CAM_PHASE_IN_BAND_RATIO="${CAM_PHASE_IN_BAND_RATIO:-0.90}"
CAM_PHASE_ONEHOT_THRESHOLD="${CAM_PHASE_ONEHOT_THRESHOLD:-0.01}"
CAM_PHASE_LCC_RATIO="${CAM_PHASE_LCC_RATIO:-0.0}"
STAGE3_PEAK_METRICS="${STAGE3_PEAK_METRICS:-0}"
STAGE3_PEAK_EVERY="${STAGE3_PEAK_EVERY:-10}"
STAGE3_PEAK_THRESHOLD="${STAGE3_PEAK_THRESHOLD:-0.50}"
STAGE3_PEAK_MIN_DISTANCE="${STAGE3_PEAK_MIN_DISTANCE:-0.25}"
STAGE3_RESIDUAL_METRICS="${STAGE3_RESIDUAL_METRICS:-0}"
STAGE3_RESIDUAL_CAM_THRESHOLD="${STAGE3_RESIDUAL_CAM_THRESHOLD:-0.50}"
STAGE3_RESIDUAL_DILATION="${STAGE3_RESIDUAL_DILATION:-0}"
STAGE3_RESIDUAL_MASK_FEATHER="${STAGE3_RESIDUAL_MASK_FEATHER:-7}"
USE_CAM_ANCHOR_GRID="${USE_CAM_ANCHOR_GRID:-1}"
L_CAM_COMPACT="${L_CAM_COMPACT:-0.1}"
PATCH="${PATCH:-${PROFILE_PATCH}}"
SHAPE_MIN_STAGE="${SHAPE_MIN_STAGE:-2}"
SHAPE_WARMUP_ITERS="${SHAPE_WARMUP_ITERS:-500}"
SHAPE_RAMP_ITERS="${SHAPE_RAMP_ITERS:-1000}"
SHAPE_RAMP_ONCE="${SHAPE_RAMP_ONCE:-0}"
SHAPE_LOSS_MODE="${SHAPE_LOSS_MODE:-legacy}"
SHAPE_MARGIN="${SHAPE_MARGIN:-0.5}"
SHAPE_START_CONF="${SHAPE_START_CONF:-0.3}"
SHAPE_CAM_MASS="${SHAPE_CAM_MASS:-0.7}"
SHAPE_CAM_MIN_PATCHES="${SHAPE_CAM_MIN_PATCHES:-3}"
SHAPE_CAM_MAX_PATCHES="${SHAPE_CAM_MAX_PATCHES:-8}"
SHAPE_LOWPASS_SIZE="${SHAPE_LOWPASS_SIZE:-${PROFILE_LOWPASS_SIZE}}"
SHAPE_LOWPASS_SIZES="${SHAPE_LOWPASS_SIZES:-${PROFILE_LOWPASS_SIZES}}"
SHAPE_NEGATIVE_MARGIN="${SHAPE_NEGATIVE_MARGIN:-0.0}"
SHAPE_GRID_SIZE="${SHAPE_GRID_SIZE:-${PROFILE_GRID_SIZE}}"
SHAPE_PART_GAP="${SHAPE_PART_GAP:-1.0}"
SHAPE_BROKEN_GAP="${SHAPE_BROKEN_GAP:-1.0}"
SHAPE_BILATERAL_KERNEL="${SHAPE_BILATERAL_KERNEL:-5}"
SHAPE_BILATERAL_SIGMA_COLOR="${SHAPE_BILATERAL_SIGMA_COLOR:-0.6666667}"
SHAPE_BILATERAL_SIGMA_SPACE="${SHAPE_BILATERAL_SIGMA_SPACE:-${PROFILE_BILATERAL_SIGMA_SPACE}}"

L_CROP_CONSISTENCY="${L_CROP_CONSISTENCY:-0}"
CROP_CONSISTENCY_MIN_STAGE="${CROP_CONSISTENCY_MIN_STAGE:-0}"
CROP_CONSISTENCY_WARMUP_ITERS="${CROP_CONSISTENCY_WARMUP_ITERS:-0}"
CROP_CONSISTENCY_RAMP_ITERS="${CROP_CONSISTENCY_RAMP_ITERS:-0}"
CROP_CONSISTENCY_EVERY="${CROP_CONSISTENCY_EVERY:-1}"
CROP_CONSISTENCY_SCALE_MIN="${CROP_CONSISTENCY_SCALE_MIN:-0.5}"
CROP_CONSISTENCY_SCALE_MAX="${CROP_CONSISTENCY_SCALE_MAX:-1.0}"
CROP_CONSISTENCY_TEMPERATURE="${CROP_CONSISTENCY_TEMPERATURE:-1.0}"
CROP_CONSISTENCY_START_CONF="${CROP_CONSISTENCY_START_CONF:-0.3}"

L_ERASE="${L_ERASE:-0}"
ERASE_RATIO="${ERASE_RATIO:-0.2}"
ERASE_K_MAX="${ERASE_K_MAX:-3}"
ERASE_ROUND_DECAY="${ERASE_ROUND_DECAY:-1.0}"
ERASE_CONF_DROP="${ERASE_CONF_DROP:-0.6}"
ERASE_CONF_ABS="${ERASE_CONF_ABS:-0.1}"
ERASE_LOSS_MODE="${ERASE_LOSS_MODE:-ce}"
ERASE_MARGIN="${ERASE_MARGIN:-1.0}"
ERASE_START_CONF="${ERASE_START_CONF:-0.3}"
ERASE_MIN_STAGE="${ERASE_MIN_STAGE:-1}"
ERASE_EVERY="${ERASE_EVERY:-1}"

case "$STRUCTURAL_PRESET" in
    1|2|4|5)
        L_EDGE=0
        SOFT_CAM_EDGE=0
        L_SHAPE=0.05
        SHAPE_START_CONF=0.3
        SHAPE_MIN_STAGE=0
        SHAPE_WARMUP_ITERS=0
        SHAPE_RAMP_ITERS=300
        SHAPE_RAMP_ONCE=1
        CAM_AREA_WARMUP_ITERS=100
        CAM_AREA_RAMP_ITERS=400
        if [[ "$STRUCTURAL_PRESET" != 5 ]]; then
            L_ERASE=0.05
            ERASE_LOSS_MODE=target_margin
            ERASE_MARGIN=1.0
            ERASE_RATIO=0.15
            ERASE_K_MAX=2
            ERASE_MIN_STAGE=0
            ERASE_EVERY=2
        fi
        ;;
esac

case "$STRUCTURAL_PRESET" in
    0) ;;
    1)
        SHAPE_LOSS_MODE=target_margin
        SHAPE_MARGIN=0.5
        ;;
    2)
        SHAPE_LOSS_MODE=cam_relative_margin
        SHAPE_MARGIN=1.0
        PATCH="${PRESET2_PATCH:-${PROFILE_FOREGROUND_PATCH}}"
        SHAPE_CAM_MASS=0.7
        SHAPE_CAM_MIN_PATCHES=3
        SHAPE_CAM_MAX_PATCHES=8
        ;;
    4)
        SHAPE_LOSS_MODE=multiscale_lowpass_margin
        SHAPE_MARGIN=1.0
        SHAPE_LOWPASS_SIZES="${PRESET4_LOWPASS_SIZES:-${PROFILE_LOWPASS_SIZES}}"
        ;;
    5)
        SHAPE_LOSS_MODE=composition_margin
        SHAPE_GRID_SIZE="${PRESET5_GRID_SIZE:-${PROFILE_GRID_SIZE}}"
        SHAPE_PART_GAP=1.0
        SHAPE_BROKEN_GAP=1.0
        # Erasing rewards evidence in the remaining regions and conflicts with this comparison.
        L_ERASE=0
        ;;
    6)
        # Grow the CAM area after seeding and release both constraints on refinement.
        L_EDGE=0
        SOFT_CAM_EDGE=0
        L_SHAPE=0
        L_ERASE=0
        L_CAM=0
        L_CAM_AREA=0.5
        L_CAM_COMPACT=0.1
        CAM_AREA_MIN_STAGE=1
        CAM_AREA_WARMUP_ITERS=100
        CAM_AREA_START_MIN=0.10
        CAM_AREA_START_MAX=0.15
        CAM_AREA_RAMP_ITERS=0
        CAM_AREA_TARGET_RAMP_ITERS=1500
        CAM_PHASE_AUTO_STOP=1
        CAM_PHASE_STOP_MIN_STAGE=-1
        CAM_PHASE_LCC_RATIO=0.80
        STAGE3_PEAK_METRICS=1
        STAGE3_RESIDUAL_METRICS=1
        USE_CAM_ANCHOR_GRID=0
        ;;
    *)
        echo "Unsupported STRUCTURAL_PRESET: $STRUCTURAL_PRESET." >&2
        exit 2
        ;;
esac

PRESET_SUFFIX=""
if [[ "$STRUCTURAL_PRESET" != 0 ]]; then
    PRESET_SUFFIX="_preset${STRUCTURAL_PRESET}"
fi

CONTROL_SUFFIX=""
case "$NO_SHAPE_CONTROL" in
    0) ;;
    1)
        L_SHAPE=0
        CONTROL_SUFFIX="_noshape"
        ;;
    *)
        echo "NO_SHAPE_CONTROL must be 0 or 1." >&2
        exit 2
        ;;
esac

SHARD_SUFFIX=""
if [[ -n "$SHARD_ID" || -n "$NUM_SHARDS" ]]; then
    if [[ ! "$SHARD_ID" =~ ^(0|[1-9][0-9]*)$ || ! "$NUM_SHARDS" =~ ^[1-9][0-9]*$ ]]; then
        echo "Set SHARD_ID to a non-negative integer and NUM_SHARDS to a positive integer." >&2
        exit 2
    fi
    if [[ -n "$BATCH_START" || -n "$BATCH_END" ]]; then
        echo "Use SHARD_ID and NUM_SHARDS or BATCH_START and BATCH_END." >&2
        exit 2
    fi
    if [[ ! "$BATCH" =~ ^[1-9][0-9]*$ || ! "$TOTAL" =~ ^[1-9][0-9]*$ \
        || "$BATCH" != "$((BATCH))" || "$TOTAL" != "$((TOTAL))" ]]; then
        echo "BATCH and TOTAL must be positive integers within the shell's integer range." >&2
        exit 2
    fi
    num_batches=$(((TOTAL - 1) / BATCH + 1))
    if [[ "$SHARD_ID" != "$((SHARD_ID))" || "$NUM_SHARDS" != "$((NUM_SHARDS))" ]] \
        || ((SHARD_ID >= NUM_SHARDS || NUM_SHARDS > num_batches)); then
        echo "Shards must satisfy 0 <= SHARD_ID < NUM_SHARDS <= $num_batches (total batches)." >&2
        exit 2
    fi

    # Give one extra batch to each of the first remainder shards.
    per_shard=$((num_batches / NUM_SHARDS))
    remainder=$((num_batches % NUM_SHARDS))
    extra_before=$SHARD_ID
    if ((SHARD_ID > remainder)); then
        extra_before=$remainder
    fi
    BATCH_START=$((SHARD_ID * per_shard + extra_before))
    BATCH_END=$((BATCH_START + per_shard + (SHARD_ID < remainder)))
    SHARD_SUFFIX="_shard${SHARD_ID}of${NUM_SHARDS}"
fi

# Use the caller's working directory for relative outputs and checkpoints.
DEFAULT_OUT="./outputs/adaptive_erase/${MODEL}_cls${TARGET_CLASS}_seed${SEED}"
OUT="${OUT:-${DEFAULT_OUT}${PRESET_SUFFIX}${CONTROL_SUFFIX}${SHARD_SUFFIX}}"

CAM_ANCHOR_ARGS=()
if [[ "${USE_CAM_ANCHOR_GRID}" == "1" ]]; then
    CAM_ANCHOR_ARGS+=(--use_cam_anchor_grid)
fi

CAM_PHASE_ARGS=()
if [[ "${CAM_PHASE_AUTO_STOP}" == "1" ]]; then
    CAM_PHASE_ARGS+=(--cam_phase_auto_stop)
fi

STAGE3_PEAK_ARGS=()
if [[ "${STAGE3_PEAK_METRICS}" == "1" || "${STAGE3_RESIDUAL_METRICS}" == "1" ]]; then
    STAGE3_PEAK_ARGS+=(--use_stage3_peak_metrics)
fi

STAGE3_RESIDUAL_ARGS=()
if [[ "${STAGE3_RESIDUAL_METRICS}" == "1" ]]; then
    STAGE3_RESIDUAL_ARGS+=(--use_stage3_residual_metrics)
fi

SOFT_CAM_ARGS=()
if [[ "${SOFT_CAM_EDGE}" == "1" ]]; then
    SOFT_CAM_ARGS+=(--use_soft_cam_edge)
fi

BALANCED_LABEL_ARGS=()
if [[ "${BALANCED_LABELS}" == "1" && "${TARGET_CLASS}" == "-1" ]]; then
    BALANCED_LABEL_ARGS+=(--balanced_labels)
fi

BATCH_RANGE_ARGS=(--batch_start "${BATCH_START:-0}")
if [[ -n "$BATCH_END" ]]; then
    BATCH_RANGE_ARGS+=(--batch_end "$BATCH_END")
fi

SHAPE_RAMP_ARGS=()
if [[ "${SHAPE_RAMP_ONCE}" == "1" ]]; then
    SHAPE_RAMP_ARGS+=(--shape_ramp_once)
fi

SHAPE_ENABLE_ARGS=()
if ! [[ "${L_SHAPE}" =~ ^0+([.]0+)?$ ]]; then
    SHAPE_ENABLE_ARGS+=(--use_shape_shuffle)
fi

TEACHER_ARGS=()
if [[ -n "${TEACHER_CHECKPOINT}" ]]; then
    TEACHER_ARGS+=(--teacher_checkpoint "${TEACHER_CHECKPOINT}")
fi

ERASE_ARGS=()
if awk -v weight="${L_ERASE}" 'BEGIN {exit !(weight + 0 > 0)}'; then
    ERASE_ARGS+=(--use_cam_erasing --save_erased_cam)
fi

COMMAND=("${PYTHON_BIN}" -u "${SRC_DIR}/shapeq.py" \
    --model_name "${MODEL}" --dataset "${DATASET}" \
    ${TEACHER_ARGS[@]+"${TEACHER_ARGS[@]}"} \
    --target_class "${TARGET_CLASS}" \
    ${BALANCED_LABEL_ARGS[@]+"${BALANCED_LABEL_ARGS[@]}"} \
    "${BATCH_RANGE_ARGS[@]}" \
    --batch_size "${BATCH}" --total_images "${TOTAL}" \
    --seed "${SEED}" --lr "${LR}" \
    --bn_patience "${BN_PATIENCE}" \
    --resolutions "${STAGES_RES}" --iters_per_stage "${STAGES_ITERS}" \
    --stage_transition_noise "${STAGE_TRANSITION_NOISE}" \
    --lambda_onehot "${L_ONEHOT}" --lambda_bn "${L_BN}" --lambda_tv "${L_TV}" \
    --lambda_l2 "${L_L2}" --lambda_edge "${L_EDGE}" --lambda_shape "${L_SHAPE}" \
    --edge_loss_mode "${EDGE_MODE}" \
    --edge_direction_weight "${EDGE_DIRECTION_W}" \
    --edge_isolation_weight "${EDGE_ISOLATION_W}" \
    --edge_multiscale_weight "${EDGE_MULTISCALE_W}" \
    ${SOFT_CAM_ARGS[@]+"${SOFT_CAM_ARGS[@]}"} \
    --soft_cam_threshold "${SOFT_CAM_THRESHOLD}" \
    --soft_cam_temperature "${SOFT_CAM_TEMPERATURE}" \
    --soft_cam_dilation "${SOFT_CAM_DILATION}" \
    --soft_cam_ema_decay "${SOFT_CAM_EMA}" \
    --edge_background_weight "${EDGE_BG_WEIGHT}" \
    --edge_background_max_ratio "${EDGE_BG_MAX_RATIO}" \
    --lambda_cam "${L_CAM}" --cam_min_entropy "${E_CAM_MIN}" \
    --cam_entropy_min_stage "${CAM_ENTROPY_MIN_STAGE}" \
    --cam_entropy_warmup_iters "${CAM_ENTROPY_WARMUP_ITERS}" \
    --cam_entropy_ramp_iters "${CAM_ENTROPY_RAMP_ITERS}" \
    --lambda_cam_area "${L_CAM_AREA}" \
    --cam_area_min "${CAM_AREA_MIN}" --cam_area_max "${CAM_AREA_MAX}" \
    --cam_area_threshold "${CAM_AREA_THRESHOLD}" \
    --cam_area_temperature "${CAM_AREA_TEMPERATURE}" \
    --cam_area_min_stage "${CAM_AREA_MIN_STAGE}" \
    --cam_area_warmup_iters "${CAM_AREA_WARMUP_ITERS}" \
    --cam_area_ramp_iters "${CAM_AREA_RAMP_ITERS}" \
    --cam_area_start_min "${CAM_AREA_START_MIN}" \
    --cam_area_start_max "${CAM_AREA_START_MAX}" \
    --cam_area_target_ramp_iters "${CAM_AREA_TARGET_RAMP_ITERS}" \
    ${CAM_PHASE_ARGS[@]+"${CAM_PHASE_ARGS[@]}"} \
    --cam_phase_stop_min_stage "${CAM_PHASE_STOP_MIN_STAGE}" \
    --cam_phase_stability_window "${CAM_PHASE_STABILITY_WINDOW}" \
    --cam_phase_area_loss_threshold "${CAM_PHASE_AREA_LOSS_THRESHOLD}" \
    --cam_phase_in_band_ratio "${CAM_PHASE_IN_BAND_RATIO}" \
    --cam_phase_onehot_threshold "${CAM_PHASE_ONEHOT_THRESHOLD}" \
    --cam_phase_lcc_ratio "${CAM_PHASE_LCC_RATIO}" \
    ${STAGE3_PEAK_ARGS[@]+"${STAGE3_PEAK_ARGS[@]}"} \
    --stage3_peak_metric_every "${STAGE3_PEAK_EVERY}" \
    --stage3_peak_threshold "${STAGE3_PEAK_THRESHOLD}" \
    --stage3_peak_min_distance "${STAGE3_PEAK_MIN_DISTANCE}" \
    ${STAGE3_RESIDUAL_ARGS[@]+"${STAGE3_RESIDUAL_ARGS[@]}"} \
    --stage3_residual_cam_threshold "${STAGE3_RESIDUAL_CAM_THRESHOLD}" \
    --stage3_residual_dilation "${STAGE3_RESIDUAL_DILATION}" \
    --stage3_residual_mask_feather "${STAGE3_RESIDUAL_MASK_FEATHER}" \
    ${CAM_ANCHOR_ARGS[@]+"${CAM_ANCHOR_ARGS[@]}"} \
    --lambda_cam_compact "${L_CAM_COMPACT}" --patch_size "${PATCH}" \
    --shape_min_stage "${SHAPE_MIN_STAGE}" \
    --shape_warmup_iters "${SHAPE_WARMUP_ITERS}" \
    --shape_ramp_iters "${SHAPE_RAMP_ITERS}" \
    ${SHAPE_RAMP_ARGS[@]+"${SHAPE_RAMP_ARGS[@]}"} \
    --shape_loss_mode "${SHAPE_LOSS_MODE}" \
    --shape_margin "${SHAPE_MARGIN}" \
    --shape_start_conf "${SHAPE_START_CONF}" \
    --shape_cam_mass_fraction "${SHAPE_CAM_MASS}" \
    --shape_cam_min_patches "${SHAPE_CAM_MIN_PATCHES}" \
    --shape_cam_max_patches "${SHAPE_CAM_MAX_PATCHES}" \
    --shape_lowpass_size "${SHAPE_LOWPASS_SIZE}" \
    --shape_lowpass_sizes "${SHAPE_LOWPASS_SIZES}" \
    --shape_negative_margin "${SHAPE_NEGATIVE_MARGIN}" \
    --shape_grid_size "${SHAPE_GRID_SIZE}" \
    --shape_part_gap "${SHAPE_PART_GAP}" \
    --shape_broken_gap "${SHAPE_BROKEN_GAP}" \
    --shape_bilateral_kernel_size "${SHAPE_BILATERAL_KERNEL}" \
    --shape_bilateral_sigma_color "${SHAPE_BILATERAL_SIGMA_COLOR}" \
    --shape_bilateral_sigma_space "${SHAPE_BILATERAL_SIGMA_SPACE}" \
    --lambda_crop_consistency "${L_CROP_CONSISTENCY}" \
    --crop_consistency_min_stage "${CROP_CONSISTENCY_MIN_STAGE}" \
    --crop_consistency_warmup_iters "${CROP_CONSISTENCY_WARMUP_ITERS}" \
    --crop_consistency_ramp_iters "${CROP_CONSISTENCY_RAMP_ITERS}" \
    --crop_consistency_every "${CROP_CONSISTENCY_EVERY}" \
    --crop_consistency_scale_min "${CROP_CONSISTENCY_SCALE_MIN}" \
    --crop_consistency_scale_max "${CROP_CONSISTENCY_SCALE_MAX}" \
    --crop_consistency_temperature "${CROP_CONSISTENCY_TEMPERATURE}" \
    --crop_consistency_start_conf "${CROP_CONSISTENCY_START_CONF}" \
    --cam_target_entropy "${E_CAM}" --edge_target_entropy "${E_EDGE}" \
    ${SHAPE_ENABLE_ARGS[@]+"${SHAPE_ENABLE_ARGS[@]}"} \
    ${ERASE_ARGS[@]+"${ERASE_ARGS[@]}"} --lambda_adv_erase "${L_ERASE}" --cam_erase_ratio "${ERASE_RATIO}" \
    --erase_k_max "${ERASE_K_MAX}" --erase_round_decay "${ERASE_ROUND_DECAY}" \
    --erase_conf_drop "${ERASE_CONF_DROP}" \
    --erase_conf_abs "${ERASE_CONF_ABS}" \
    --erase_loss_mode "${ERASE_LOSS_MODE}" \
    --erase_margin "${ERASE_MARGIN}" \
    --erase_start_conf "${ERASE_START_CONF}" \
    --erase_min_stage "${ERASE_MIN_STAGE}" \
    --erase_every "${ERASE_EVERY}" \
    --save_cam_vis \
    --output_dir "${OUT}")

case "${DRY_RUN:-0}" in
    1)
        # Quote non-ASCII path bytes consistently on older Bash versions.
        export LC_ALL=C
        printf 'CUDA_VISIBLE_DEVICES=%q' "$GPU"
        printf ' %q' "${COMMAND[@]}"
        printf '\n'
        exit 0
        ;;
    0) ;;
    *)
        echo 'DRY_RUN must be 0 or 1.' >&2
        exit 2
        ;;
esac

printf 'Generating %s images with %s (%s) into %s\n' "$TOTAL" "$MODEL" "$DATASET" "$OUT"
CUDA_VISIBLE_DEVICES="$GPU" "${COMMAND[@]}"
