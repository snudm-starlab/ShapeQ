#!/usr/bin/env bash
# =============================================================================
# Adaptive multi-erase (confidence-gated cascade) 생성 실험 — 경량/시각화용.
#
# shapeq_adaptive_erase.py의 adaptive erase + structural objective를 실행한다.
#
# 목적: QAT까지 가기 전에, cascade가 실제로 동작하는지 눈으로 확인.
#   - 로그의 AdvErase histogram에서 샘플별 round 수가 달라지는지
#   - stageX_.../cam/ 의 erase 전(camoverlay) vs 후(erased_camoverlay) CAM 비교
#
# ImageNet recipe(multi-stage 84,140,224) 기반, 단일 클래스 소량 생성.
# 값은 env로 override 가능.
# =============================================================================
set -euo pipefail
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while [ "${SRC_DIR}" != "/" ] && [ ! -f "${SRC_DIR}/shapeq_adaptive_erase.py" ]; do
    SRC_DIR="$(dirname "${SRC_DIR}")"
done
[ -f "${SRC_DIR}/shapeq_adaptive_erase.py" ] || SRC_DIR="$(pwd)"
cd "${SRC_DIR}"

MODEL="${MODEL:-resnet18}"
DATASET="${DATASET:-imagenet}"
# TARGET_CLASS="${TARGET_CLASS:-281}"   # tabby cat (눈 뚜렷 → cascade 관찰 용이)
TARGET_CLASS="${TARGET_CLASS:--1}"
BATCH="${BATCH:-320}"
TOTAL="${TOTAL:-640}"
BALANCED_LABELS="${BALANCED_LABELS:-1}"
SEED="${SEED:-0}"
GPU="${GPU:-0}"
STRUCTURAL_PRESET="${STRUCTURAL_PRESET:-0}"
NO_SHAPE_CONTROL="${NO_SHAPE_CONTROL:-0}"
BATCH_START="${BATCH_START:-0}"
BATCH_END="${BATCH_END:-}"
SHARD_ID="${SHARD_ID:-}"
NUM_SHARDS="${NUM_SHARDS:-}"

# multi-stage recipe (config_imagenet.env 기준)
STAGES_RES="${STAGES_RES:-84,140,224}"
STAGES_ITERS="${STAGES_ITERS:-2500,2500,3500}"   # 시각화용으로 약간 축소 (원본 2500/2500/3500)
STAGE_TRANSITION_NOISE="${STAGE_TRANSITION_NOISE:-0.02}"
ALLOW_FINAL_LATENT_UPSAMPLE="${ALLOW_FINAL_LATENT_UPSAMPLE:-0}"
LR="${LR:-0.02}"
BN_PATIENCE="${BN_PATIENCE:-0}"   # 0 disables BN-loss early stopping

# base loss (working recipe)
L_ONEHOT="${L_ONEHOT:-0.3}"; L_BN="${L_BN:-1.0}"; L_TV="${L_TV:-0.3}"
L_L2="${L_L2:-0.5}"; L_EDGE="${L_EDGE:-0.3}"; L_SHAPE="${L_SHAPE:-0}"
# contour=새 multi-scale contour continuity, entropy=보존된 기존 edge entropy
EDGE_MODE="${EDGE_MODE:-contour}"
EDGE_DIRECTION_W="${EDGE_DIRECTION_W:-1.0}"
EDGE_ISOLATION_W="${EDGE_ISOLATION_W:-0.5}"
EDGE_MULTISCALE_W="${EDGE_MULTISCALE_W:-0.5}"
SOFT_CAM_EDGE="${SOFT_CAM_EDGE:-1}"
SOFT_CAM_THRESHOLD="${SOFT_CAM_THRESHOLD:-0.35}"
SOFT_CAM_TEMPERATURE="${SOFT_CAM_TEMPERATURE:-0.12}"
SOFT_CAM_DILATION="${SOFT_CAM_DILATION:-15}"
SOFT_CAM_EMA="${SOFT_CAM_EMA:-0.8}"
# 우선 metric-only. 충돌 확인 후 0보다 크게 설정해 외부 edge를 억제한다.
EDGE_BG_WEIGHT="${EDGE_BG_WEIGHT:-0.0}"
EDGE_BG_MAX_RATIO="${EDGE_BG_MAX_RATIO:-0.65}"
L_CAM="${L_CAM:-0.0}"   # entropy loss; fixed-area 실험에서는 off
E_CAM_MIN="${E_CAM_MIN:-2.5}"; E_CAM="${E_CAM:-3.0}"; E_EDGE="${E_EDGE:-8.7}"
CAM_ENTROPY_MIN_STAGE="${CAM_ENTROPY_MIN_STAGE:-1}"
CAM_ENTROPY_WARMUP_ITERS="${CAM_ENTROPY_WARMUP_ITERS:-300}"
CAM_ENTROPY_RAMP_ITERS="${CAM_ENTROPY_RAMP_ITERS:-500}"
L_CAM_AREA="${L_CAM_AREA:-0.5}"
CAM_AREA_MIN="${CAM_AREA_MIN:-0.30}"
CAM_AREA_MAX="${CAM_AREA_MAX:-0.40}"
CAM_AREA_THRESHOLD="${CAM_AREA_THRESHOLD:-0.5}"
CAM_AREA_TEMPERATURE="${CAM_AREA_TEMPERATURE:-0.1}"
CAM_AREA_MIN_STAGE="${CAM_AREA_MIN_STAGE:-0}"
CAM_AREA_WARMUP_ITERS="${CAM_AREA_WARMUP_ITERS:-500}"
CAM_AREA_RAMP_ITERS="${CAM_AREA_RAMP_ITERS:-1000}"
USE_CAM_ANCHOR_GRID="${USE_CAM_ANCHOR_GRID:-1}"
# local shape 레버 (이전엔 인자 자체가 없어 엔진 기본값 0.5/4 가 숨어있었음)
L_CAM_COMPACT="${L_CAM_COMPACT:-0.1}"   # 과도한 CAM collapse를 피하도록 완화
PATCH="${PATCH:-16}"                     # patch-shuffle 크기. 4=너무 잘아 전역만 압박, 8~16=part-level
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
SHAPE_LOWPASS_SIZE="${SHAPE_LOWPASS_SIZE:-56}"
SHAPE_LOWPASS_SIZES="${SHAPE_LOWPASS_SIZES:-28,40,56}"
SHAPE_NEGATIVE_MARGIN="${SHAPE_NEGATIVE_MARGIN:-0.0}"
SHAPE_GRID_SIZE="${SHAPE_GRID_SIZE:-6}"
SHAPE_BILATERAL_KERNEL="${SHAPE_BILATERAL_KERNEL:-5}"
SHAPE_BILATERAL_SIGMA_COLOR="${SHAPE_BILATERAL_SIGMA_COLOR:-0.6666667}"
SHAPE_BILATERAL_SIGMA_SPACE="${SHAPE_BILATERAL_SIGMA_SPACE:-75.0}"

# Stage 0 CAM blob을 이후 foreground로 만드는 optimization support.
USE_BLOB_FOREGROUND="${USE_BLOB_FOREGROUND:-0}"
BLOB_LOCK_STAGE="${BLOB_LOCK_STAGE:-0}"
BLOB_THRESHOLD="${BLOB_THRESHOLD:-0.35}"
BLOB_TEMPERATURE="${BLOB_TEMPERATURE:-0.10}"
BLOB_DILATION="${BLOB_DILATION:-15}"
BLOB_OUTSIDE_GRAD_SCALE="${BLOB_OUTSIDE_GRAD_SCALE:-0.10}"
BLOB_BACKGROUND_AMPLITUDE="${BLOB_BACKGROUND_AMPLITUDE:-0.10}"
BLOB_BACKGROUND_GRID="${BLOB_BACKGROUND_GRID:-7}"
BLOB_BACKGROUND_MODE="${BLOB_BACKGROUND_MODE:-dynamic}"
BLOB_ERASE_MIN_MASK="${BLOB_ERASE_MIN_MASK:-0.50}"

# 최종 foreground/blob은 고정하고 fixed 저해상도 배경만 BN으로 보정.
# 0이면 기존 생성 흐름과 완전히 동일하다.
BLOB_BN_REFINE_ITERS="${BLOB_BN_REFINE_ITERS:-0}"
BLOB_BN_REFINE_LR="${BLOB_BN_REFINE_LR:-0.01}"
BLOB_BN_REFINE_TARGET="${BLOB_BN_REFINE_TARGET:-0.10}"
BLOB_BN_REFINE_TARGET_PATIENCE="${BLOB_BN_REFINE_TARGET_PATIENCE:-20}"
BLOB_BN_REFINE_TV="${BLOB_BN_REFINE_TV:-0.05}"
BLOB_BN_REFINE_L2="${BLOB_BN_REFINE_L2:-0.05}"
BLOB_BN_REFINE_CLASS_MARGIN="${BLOB_BN_REFINE_CLASS_MARGIN:-1.0}"
BLOB_BN_REFINE_CLASS_WEIGHT="${BLOB_BN_REFINE_CLASS_WEIGHT:-1.0}"
BLOB_BN_REFINE_MAX_AMPLITUDE="${BLOB_BN_REFINE_MAX_AMPLITUDE:-0.25}"
BLOB_BN_REFINE_LOG_INTERVAL="${BLOB_BN_REFINE_LOG_INTERVAL:-10}"

# ---- Adaptive multi-erase 파라미터 ----
L_ERASE="${L_ERASE:-0}"          # lambda_adv_erase
ERASE_RATIO="${ERASE_RATIO:-0.2}"   # round당 추가 마스킹 비율 (3 round ≈ 0.6)
ERASE_K_MAX="${ERASE_K_MAX:-3}"
ERASE_CONF_DROP="${ERASE_CONF_DROP:-0.6}"
ERASE_CONF_ABS="${ERASE_CONF_ABS:-0.1}"
ERASE_LOSS_MODE="${ERASE_LOSS_MODE:-ce}"
ERASE_MARGIN="${ERASE_MARGIN:-1.0}"
ERASE_START_CONF="${ERASE_START_CONF:-0.3}"   # 객체 형성 전 조기 erase 방지
ERASE_MIN_STAGE="${ERASE_MIN_STAGE:-1}"       # stage0(coarse 84) 배제
ERASE_EVERY="${ERASE_EVERY:-1}"               # 시각화용 매 iter (비용 크면 ↑)

# 재현 가능한 구조 실험 preset. preset 1/2/4는 이전 A/B 재현용이며,
# preset 3이 현재의 fixed-blob foreground 실험이다.
if [[ "${STRUCTURAL_PRESET}" == "1" ]]; then
    L_EDGE=0
    SOFT_CAM_EDGE=0
    L_SHAPE=0.05
    SHAPE_LOSS_MODE=target_margin
    SHAPE_MARGIN=0.5
    SHAPE_START_CONF=0.3
    SHAPE_MIN_STAGE=0
    SHAPE_WARMUP_ITERS=0
    SHAPE_RAMP_ITERS=300
    SHAPE_RAMP_ONCE=1
    L_ERASE=0.05
    ERASE_LOSS_MODE=target_margin
    ERASE_MARGIN=1.0
    ERASE_RATIO=0.15
    ERASE_K_MAX=2
    ERASE_MIN_STAGE=0
    ERASE_EVERY=2
    CAM_AREA_WARMUP_ITERS=100
    CAM_AREA_RAMP_ITERS=400
elif [[ "${STRUCTURAL_PRESET}" == "2" ]]; then
    # preset 1은 기존 16x16 전체 shuffle A/B 재현용으로 보존한다.
    # preset 2는 detached clean CAM이 선택한 56x56 macro-patch만
    # 샘플별로 섞고, background는 그대로 둔 채 clean 대비 margin drop을 본다.
    L_EDGE=0
    SOFT_CAM_EDGE=0
    L_SHAPE=0.05
    PATCH=56
    SHAPE_LOSS_MODE=cam_relative_margin
    SHAPE_MARGIN=1.0
    SHAPE_START_CONF=0.3
    SHAPE_CAM_MASS=0.7
    SHAPE_CAM_MIN_PATCHES=3
    SHAPE_CAM_MAX_PATCHES=8
    SHAPE_MIN_STAGE=0
    SHAPE_WARMUP_ITERS=0
    SHAPE_RAMP_ITERS=300
    SHAPE_RAMP_ONCE=1
    L_ERASE=0.05
    ERASE_LOSS_MODE=target_margin
    ERASE_MARGIN=1.0
    ERASE_RATIO=0.15
    ERASE_K_MAX=2
    ERASE_MIN_STAGE=0
    ERASE_EVERY=2
    CAM_AREA_WARMUP_ITERS=100
    CAM_AREA_RAMP_ITERS=400
elif [[ "${STRUCTURAL_PRESET}" == "3" ]]; then
    # preset 3: Stage 0에서 만들어진 단일 anchored CAM blob을 고정한다.
    # 이후 class/CAM/erase와 BN은 실제 저장될 full blob view를 사용한다.
    # 배경은 detach하고 TV/L2의 바깥 gradient도 0.1배로 제한한다.
    L_EDGE=0
    SOFT_CAM_EDGE=0
    L_SHAPE=0
    USE_BLOB_FOREGROUND=1
    BLOB_LOCK_STAGE=0
    BLOB_THRESHOLD=0.35
    BLOB_TEMPERATURE=0.10
    BLOB_DILATION=15
    BLOB_OUTSIDE_GRAD_SCALE=0.10
    BLOB_BACKGROUND_AMPLITUDE=0.10
    BLOB_BACKGROUND_GRID=7
    BLOB_ERASE_MIN_MASK=0.50
    L_ERASE=0.05
    ERASE_LOSS_MODE=target_margin
    ERASE_MARGIN=1.0
    ERASE_RATIO=0.15
    ERASE_K_MAX=2
    ERASE_MIN_STAGE=1
    ERASE_EVERY=2
    CAM_AREA_WARMUP_ITERS=100
    CAM_AREA_RAMP_ITERS=400
elif [[ "${STRUCTURAL_PRESET}" == "4" ]]; then
    # preset 4: 28 -> 40 -> 56 low-pass view를 iteration마다 순환한다.
    # 고정 해상도 하나에만 맞춘 coarse shortcut을 줄이면서 forward 수는
    # preset 3과 동일하게 유지한다.
    L_EDGE=0
    SOFT_CAM_EDGE=0
    L_SHAPE=0.05
    SHAPE_LOSS_MODE=multiscale_lowpass_margin
    SHAPE_MARGIN=1.0
    SHAPE_START_CONF=0.3
    SHAPE_LOWPASS_SIZES=28,40,56
    SHAPE_MIN_STAGE=0
    SHAPE_WARMUP_ITERS=0
    SHAPE_RAMP_ITERS=300
    SHAPE_RAMP_ONCE=1
    L_ERASE=0.05
    ERASE_LOSS_MODE=target_margin
    ERASE_MARGIN=1.0
    ERASE_RATIO=0.15
    ERASE_K_MAX=2
    ERASE_MIN_STAGE=0
    ERASE_EVERY=2
    CAM_AREA_WARMUP_ITERS=100
    CAM_AREA_RAMP_ITERS=400
fi

# Exact no-shape control: preset이 설정한 다른 값은 건드리지 않고 기존
# shape branch만 끈다. preset 3은 이미 L_SHAPE=0이므로 결과에 추가 영향이 없다.
if [[ "${NO_SHAPE_CONTROL}" == "1" ]]; then
    L_SHAPE=0
elif [[ "${NO_SHAPE_CONTROL}" != "0" ]]; then
    echo "NO_SHAPE_CONTROL은 0 또는 1이어야 합니다." >&2
    exit 2
fi

# 분산 생성에서도 TOTAL은 global 총량으로 유지하고 batch 구간만 나눈다.
# server별로 TOTAL을 줄이면 서로 다른 label schedule이 생겨 전체 균형이 깨진다.
if [[ -n "${SHARD_ID}" || -n "${NUM_SHARDS}" ]]; then
    [[ -n "${SHARD_ID}" && -n "${NUM_SHARDS}" ]] || {
        echo "SHARD_ID와 NUM_SHARDS는 함께 지정해야 합니다." >&2
        exit 2
    }
    (( NUM_SHARDS > 0 && SHARD_ID >= 0 && SHARD_ID < NUM_SHARDS )) || {
        echo "0 <= SHARD_ID < NUM_SHARDS 조건이 필요합니다." >&2
        exit 2
    }
    NUM_BATCHES=$(( (TOTAL + BATCH - 1) / BATCH ))
    SHARD_BASE=$(( NUM_BATCHES / NUM_SHARDS ))
    SHARD_REMAINDER=$(( NUM_BATCHES % NUM_SHARDS ))
    if (( SHARD_ID < SHARD_REMAINDER )); then
        BATCH_START=$(( SHARD_ID * (SHARD_BASE + 1) ))
        BATCH_END=$(( BATCH_START + SHARD_BASE + 1 ))
    else
        BATCH_START=$(( SHARD_REMAINDER * (SHARD_BASE + 1) + (SHARD_ID - SHARD_REMAINDER) * SHARD_BASE ))
        BATCH_END=$(( BATCH_START + SHARD_BASE ))
    fi
    CONTROL_SUFFIX=""
    [[ "${NO_SHAPE_CONTROL}" == "1" ]] && CONTROL_SUFFIX="_noshape"
    DEFAULT_OUT="./outputs/adaptive_erase/${MODEL}_cls${TARGET_CLASS}_seed${SEED}${CONTROL_SUFFIX}_shard${SHARD_ID}of${NUM_SHARDS}"
else
    CONTROL_SUFFIX=""
    [[ "${NO_SHAPE_CONTROL}" == "1" ]] && CONTROL_SUFFIX="_noshape"
    DEFAULT_OUT="./outputs/adaptive_erase/${MODEL}_cls${TARGET_CLASS}_seed${SEED}${CONTROL_SUFFIX}"
fi
OUT="${OUT:-${DEFAULT_OUT}}"

echo "=============================================================="
echo "  Adaptive multi-erase 생성 실험"
echo "  structural_preset=${STRUCTURAL_PRESET}"
echo "  no_shape_control=${NO_SHAPE_CONTROL} (1이면 preset의 shape branch만 비활성화)"
echo "  stages=${STAGES_RES} iters=${STAGES_ITERS}  class=${TARGET_CLASS}"
echo "  transition_noise=${STAGE_TRANSITION_NOISE} allow_final_latent_upsample=${ALLOW_FINAL_LATENT_UPSAMPLE}"
echo "  batch=${BATCH} total=${TOTAL} balanced_labels=${BALANCED_LABELS}"
echo "  global_batch_range=[${BATCH_START},${BATCH_END:-auto}) shard=${SHARD_ID:-none}/${NUM_SHARDS:-none}"
echo "  lr=${LR} bn_patience=${BN_PATIENCE}"
echo "  shape=${L_SHAPE} patch=${PATCH} cam=${L_CAM}/H[${E_CAM_MIN},${E_CAM}] cam_compact=${L_CAM_COMPACT} tv=${L_TV}"
echo "  edge=${L_EDGE} mode=${EDGE_MODE} dir/iso/ms=${EDGE_DIRECTION_W}/${EDGE_ISOLATION_W}/${EDGE_MULTISCALE_W} legacy_entropy_target=${E_EDGE}"
echo "  soft_cam_edge=${SOFT_CAM_EDGE} threshold/temp/dilate/ema=${SOFT_CAM_THRESHOLD}/${SOFT_CAM_TEMPERATURE}/${SOFT_CAM_DILATION}/${SOFT_CAM_EMA}"
echo "  edge_bg_weight=${EDGE_BG_WEIGHT} max_ratio=${EDGE_BG_MAX_RATIO} (0=metric-only)"
echo "  shape_min_stage=${SHAPE_MIN_STAGE} warmup=${SHAPE_WARMUP_ITERS} ramp=${SHAPE_RAMP_ITERS}"
echo "  shape_loss=${SHAPE_LOSS_MODE} margin=${SHAPE_MARGIN} start_conf=${SHAPE_START_CONF} ramp_once=${SHAPE_RAMP_ONCE}"
echo "  shape_cam_foreground=mass${SHAPE_CAM_MASS} patches=[${SHAPE_CAM_MIN_PATCHES},${SHAPE_CAM_MAX_PATCHES}]"
echo "  shape_lowpass_size=${SHAPE_LOWPASS_SIZE}"
echo "  shape_lowpass_sizes=${SHAPE_LOWPASS_SIZES}"
echo "  shape_controlled=grid${SHAPE_GRID_SIZE} pos_margin=${SHAPE_MARGIN} neg_margin=${SHAPE_NEGATIVE_MARGIN}"
echo "  bilateral=kernel${SHAPE_BILATERAL_KERNEL} sigma_color/space=${SHAPE_BILATERAL_SIGMA_COLOR}/${SHAPE_BILATERAL_SIGMA_SPACE}"
echo "  blob_foreground=${USE_BLOB_FOREGROUND} lock_stage=${BLOB_LOCK_STAGE} threshold/temp/dilate=${BLOB_THRESHOLD}/${BLOB_TEMPERATURE}/${BLOB_DILATION}"
echo "  blob_grad_outside=${BLOB_OUTSIDE_GRAD_SCALE} bg_amp/grid/mode=${BLOB_BACKGROUND_AMPLITUDE}/${BLOB_BACKGROUND_GRID}/${BLOB_BACKGROUND_MODE} erase_min_mask=${BLOB_ERASE_MIN_MASK}"
echo "  blob_bn_refine=iters${BLOB_BN_REFINE_ITERS} lr=${BLOB_BN_REFINE_LR} target=${BLOB_BN_REFINE_TARGET} tv/l2=${BLOB_BN_REFINE_TV}/${BLOB_BN_REFINE_L2} margin=${BLOB_BN_REFINE_CLASS_MARGIN}"
echo "  cam_entropy_min_stage=${CAM_ENTROPY_MIN_STAGE} warmup=${CAM_ENTROPY_WARMUP_ITERS} ramp=${CAM_ENTROPY_RAMP_ITERS}"
echo "  cam_area=${L_CAM_AREA}/A[${CAM_AREA_MIN},${CAM_AREA_MAX}] threshold=${CAM_AREA_THRESHOLD} temperature=${CAM_AREA_TEMPERATURE}"
echo "  cam_area_min_stage=${CAM_AREA_MIN_STAGE} warmup=${CAM_AREA_WARMUP_ITERS} ramp=${CAM_AREA_RAMP_ITERS} ramp_once=1"
echo "  cam_anchor_grid=${USE_CAM_ANCHOR_GRID} anchors=[1/3,1/2,2/3]^2 nearest-clean-centroid"
echo "  k_max=${ERASE_K_MAX} conf_drop=${ERASE_CONF_DROP} conf_abs=${ERASE_CONF_ABS}"
echo "  erase_loss=${ERASE_LOSS_MODE} margin=${ERASE_MARGIN}"
echo "  start_conf=${ERASE_START_CONF} min_stage=${ERASE_MIN_STAGE} every=${ERASE_EVERY}"
echo "  out=${OUT}"
echo "=============================================================="

CAM_ANCHOR_ARGS=()
if [[ "${USE_CAM_ANCHOR_GRID}" == "1" ]]; then
    CAM_ANCHOR_ARGS+=(--use_cam_anchor_grid)
fi

SOFT_CAM_ARGS=()
if [[ "${SOFT_CAM_EDGE}" == "1" ]]; then
    SOFT_CAM_ARGS+=(--use_soft_cam_edge)
fi

BLOB_FOREGROUND_ARGS=()
if [[ "${USE_BLOB_FOREGROUND}" == "1" ]]; then
    BLOB_FOREGROUND_ARGS+=(--use_blob_foreground)
fi

FINAL_LATENT_ARGS=()
if [[ "${ALLOW_FINAL_LATENT_UPSAMPLE}" == "1" ]]; then
    FINAL_LATENT_ARGS+=(--allow_final_latent_upsample)
elif [[ "${ALLOW_FINAL_LATENT_UPSAMPLE}" != "0" ]]; then
    echo "ALLOW_FINAL_LATENT_UPSAMPLE은 0 또는 1이어야 합니다." >&2
    exit 2
fi

BALANCED_LABEL_ARGS=()
if [[ "${BALANCED_LABELS}" == "1" && "${TARGET_CLASS}" == "-1" ]]; then
    BALANCED_LABEL_ARGS+=(--balanced_labels)
fi

BATCH_RANGE_ARGS=(--batch_start "${BATCH_START}")
if [[ -n "${BATCH_END}" ]]; then
    BATCH_RANGE_ARGS+=(--batch_end "${BATCH_END}")
fi

SHAPE_RAMP_ARGS=()
if [[ "${SHAPE_RAMP_ONCE}" == "1" ]]; then
    SHAPE_RAMP_ARGS+=(--shape_ramp_once)
fi

SHAPE_ENABLE_ARGS=()
if ! [[ "${L_SHAPE}" =~ ^0+([.]0+)?$ ]]; then
    SHAPE_ENABLE_ARGS+=(--use_shape_shuffle)
fi

CUDA_VISIBLE_DEVICES="${GPU}" python -u shapeq_adaptive_erase.py \
    --model_name "${MODEL}" --dataset "${DATASET}" \
    --target_class "${TARGET_CLASS}" \
    ${BALANCED_LABEL_ARGS[@]+"${BALANCED_LABEL_ARGS[@]}"} \
    "${BATCH_RANGE_ARGS[@]}" \
    --batch_size "${BATCH}" --total_images "${TOTAL}" \
    --seed "${SEED}" --lr "${LR}" \
    --bn_patience "${BN_PATIENCE}" \
    --resolutions "${STAGES_RES}" --iters_per_stage "${STAGES_ITERS}" \
    --stage_transition_noise "${STAGE_TRANSITION_NOISE}" \
    ${FINAL_LATENT_ARGS[@]+"${FINAL_LATENT_ARGS[@]}"} \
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
    ${CAM_ANCHOR_ARGS[@]+"${CAM_ANCHOR_ARGS[@]}"} \
    ${BLOB_FOREGROUND_ARGS[@]+"${BLOB_FOREGROUND_ARGS[@]}"} \
    --blob_lock_stage "${BLOB_LOCK_STAGE}" \
    --blob_threshold "${BLOB_THRESHOLD}" \
    --blob_temperature "${BLOB_TEMPERATURE}" \
    --blob_dilation "${BLOB_DILATION}" \
    --blob_outside_grad_scale "${BLOB_OUTSIDE_GRAD_SCALE}" \
    --blob_background_amplitude "${BLOB_BACKGROUND_AMPLITUDE}" \
    --blob_background_grid "${BLOB_BACKGROUND_GRID}" \
    --blob_background_mode "${BLOB_BACKGROUND_MODE}" \
    --blob_bn_refine_iters "${BLOB_BN_REFINE_ITERS}" \
    --blob_bn_refine_lr "${BLOB_BN_REFINE_LR}" \
    --blob_bn_refine_target "${BLOB_BN_REFINE_TARGET}" \
    --blob_bn_refine_target_patience "${BLOB_BN_REFINE_TARGET_PATIENCE}" \
    --blob_bn_refine_tv "${BLOB_BN_REFINE_TV}" \
    --blob_bn_refine_l2 "${BLOB_BN_REFINE_L2}" \
    --blob_bn_refine_class_margin "${BLOB_BN_REFINE_CLASS_MARGIN}" \
    --blob_bn_refine_class_weight "${BLOB_BN_REFINE_CLASS_WEIGHT}" \
    --blob_bn_refine_max_amplitude "${BLOB_BN_REFINE_MAX_AMPLITUDE}" \
    --blob_bn_refine_log_interval "${BLOB_BN_REFINE_LOG_INTERVAL}" \
    --blob_erase_min_mask "${BLOB_ERASE_MIN_MASK}" \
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
    --shape_bilateral_kernel_size "${SHAPE_BILATERAL_KERNEL}" \
    --shape_bilateral_sigma_color "${SHAPE_BILATERAL_SIGMA_COLOR}" \
    --shape_bilateral_sigma_space "${SHAPE_BILATERAL_SIGMA_SPACE}" \
    --cam_target_entropy "${E_CAM}" --edge_target_entropy "${E_EDGE}" \
    ${SHAPE_ENABLE_ARGS[@]+"${SHAPE_ENABLE_ARGS[@]}"} \
    --use_cam_erasing --lambda_adv_erase "${L_ERASE}" --cam_erase_ratio "${ERASE_RATIO}" \
    --erase_k_max "${ERASE_K_MAX}" \
    --erase_conf_drop "${ERASE_CONF_DROP}" \
    --erase_conf_abs "${ERASE_CONF_ABS}" \
    --erase_loss_mode "${ERASE_LOSS_MODE}" \
    --erase_margin "${ERASE_MARGIN}" \
    --erase_start_conf "${ERASE_START_CONF}" \
    --erase_min_stage "${ERASE_MIN_STAGE}" \
    --erase_every "${ERASE_EVERY}" \
    --save_cam_vis --save_erased_cam \
    --output_dir "${OUT}"

echo ""
echo "완료. 확인:"
echo "  - 로그의 'AdvErase(...,hist=0:n0,1:n1,...)'로 샘플별 round 분포 확인"
echo "  - ${OUT}/stageX_.../cam/ (camoverlay=erase전, erased_camoverlay=erase후, mask)"
if [[ "${USE_BLOB_FOREGROUND}" == "1" ]]; then
    echo "  - lock stage의 cam/blob_mask_locked.png와 blob_view_locked.png 확인"
    echo "  - 이후 stage의 cam/blob_view_iter*.png 및 blob_camoverlay_iter*.png 확인"
fi
echo "  - 기존 mode: shape_foreground/shape_shuffle/shape_lowpass_iter*.png 확인"
echo "  - cam/softcam_union_iter*.png와 로그 softA/bgR/bgL로 soft CAM 확인"
echo "  - loss history의 blob_* 및 erase_rounds_* 컬럼 확인"
if [[ "${BLOB_BN_REFINE_ITERS}" != "0" ]]; then
    echo "  - ${OUT}/bn_refinement/before_grid_batch0000.png"
    echo "  - ${OUT}/bn_refinement/after_grid_batch0000.png"
    echo "  - ${OUT}/bn_refinement/bn_refinement_summary_batch0000.txt"
fi
