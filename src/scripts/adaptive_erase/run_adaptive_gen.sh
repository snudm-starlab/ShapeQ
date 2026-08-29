#!/usr/bin/env bash
# =============================================================================
# Adaptive multi-erase (confidence-gated cascade) 생성 실험 — 경량/시각화용.
#
# 별도 파일 shapeq_adaptive_erase.py (원본 비침습 subclass) 를 실행한다.
# 원본 shapeq_coarse2fine_multistage.py 는 '단일 erase'로 그대로 남아있으므로,
# 같은 --seed 로 두 스크립트를 돌리면 단일 vs adaptive A/B 가 된다.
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
SEED="${SEED:-0}"
GPU="${GPU:-0}"

# multi-stage recipe (config_imagenet.env 기준)
STAGES_RES="${STAGES_RES:-84,140,224}"
STAGES_ITERS="${STAGES_ITERS:-2500,2500,3500}"   # 시각화용으로 약간 축소 (원본 2500/2500/3500)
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

# ---- Adaptive multi-erase 파라미터 ----
L_ERASE="${L_ERASE:-0}"          # lambda_adv_erase
ERASE_RATIO="${ERASE_RATIO:-0.2}"   # round당 추가 마스킹 비율 (3 round ≈ 0.6)
ERASE_K_MAX="${ERASE_K_MAX:-3}"
ERASE_CONF_DROP="${ERASE_CONF_DROP:-0.6}"
ERASE_CONF_ABS="${ERASE_CONF_ABS:-0.1}"
ERASE_START_CONF="${ERASE_START_CONF:-0.3}"   # 객체 형성 전 조기 erase 방지
ERASE_MIN_STAGE="${ERASE_MIN_STAGE:-1}"       # stage0(coarse 84) 배제
ERASE_EVERY="${ERASE_EVERY:-1}"               # 시각화용 매 iter (비용 크면 ↑)

OUT="${OUT:-./outputs/adaptive_erase/${MODEL}_cls${TARGET_CLASS}_seed${SEED}}"

echo "=============================================================="
echo "  Adaptive multi-erase 생성 실험"
echo "  stages=${STAGES_RES} iters=${STAGES_ITERS}  class=${TARGET_CLASS}"
echo "  lr=${LR} bn_patience=${BN_PATIENCE}"
echo "  shape=${L_SHAPE} patch=${PATCH} cam=${L_CAM}/H[${E_CAM_MIN},${E_CAM}] cam_compact=${L_CAM_COMPACT} tv=${L_TV}"
echo "  edge=${L_EDGE} mode=${EDGE_MODE} dir/iso/ms=${EDGE_DIRECTION_W}/${EDGE_ISOLATION_W}/${EDGE_MULTISCALE_W} legacy_entropy_target=${E_EDGE}"
echo "  soft_cam_edge=${SOFT_CAM_EDGE} threshold/temp/dilate/ema=${SOFT_CAM_THRESHOLD}/${SOFT_CAM_TEMPERATURE}/${SOFT_CAM_DILATION}/${SOFT_CAM_EMA}"
echo "  edge_bg_weight=${EDGE_BG_WEIGHT} max_ratio=${EDGE_BG_MAX_RATIO} (0=metric-only)"
echo "  shape_min_stage=${SHAPE_MIN_STAGE} warmup=${SHAPE_WARMUP_ITERS} ramp=${SHAPE_RAMP_ITERS}"
echo "  cam_entropy_min_stage=${CAM_ENTROPY_MIN_STAGE} warmup=${CAM_ENTROPY_WARMUP_ITERS} ramp=${CAM_ENTROPY_RAMP_ITERS}"
echo "  cam_area=${L_CAM_AREA}/A[${CAM_AREA_MIN},${CAM_AREA_MAX}] threshold=${CAM_AREA_THRESHOLD} temperature=${CAM_AREA_TEMPERATURE}"
echo "  cam_area_min_stage=${CAM_AREA_MIN_STAGE} warmup=${CAM_AREA_WARMUP_ITERS} ramp=${CAM_AREA_RAMP_ITERS} ramp_once=1"
echo "  cam_anchor_grid=${USE_CAM_ANCHOR_GRID} anchors=[1/3,1/2,2/3]^2 nearest-clean-centroid"
echo "  k_max=${ERASE_K_MAX} conf_drop=${ERASE_CONF_DROP} conf_abs=${ERASE_CONF_ABS}"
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

CUDA_VISIBLE_DEVICES="${GPU}" python -u shapeq_adaptive_erase.py \
    --model_name "${MODEL}" --dataset "${DATASET}" \
    --target_class "${TARGET_CLASS}" \
    --batch_size "${BATCH}" --total_images "${TOTAL}" \
    --seed "${SEED}" --lr "${LR}" \
    --bn_patience "${BN_PATIENCE}" \
    --resolutions "${STAGES_RES}" --iters_per_stage "${STAGES_ITERS}" \
    --stage_transition_noise 0.02 \
    --lambda_onehot "${L_ONEHOT}" --lambda_bn "${L_BN}" --lambda_tv "${L_TV}" \
    --lambda_l2 "${L_L2}" --lambda_edge "${L_EDGE}" --lambda_shape "${L_SHAPE}" \
    --edge_loss_mode "${EDGE_MODE}" \
    --edge_direction_weight "${EDGE_DIRECTION_W}" \
    --edge_isolation_weight "${EDGE_ISOLATION_W}" \
    --edge_multiscale_weight "${EDGE_MULTISCALE_W}" \
    "${SOFT_CAM_ARGS[@]}" \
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
    "${CAM_ANCHOR_ARGS[@]}" \
    --lambda_cam_compact "${L_CAM_COMPACT}" --patch_size "${PATCH}" \
    --shape_min_stage "${SHAPE_MIN_STAGE}" \
    --shape_warmup_iters "${SHAPE_WARMUP_ITERS}" \
    --shape_ramp_iters "${SHAPE_RAMP_ITERS}" \
    --cam_target_entropy "${E_CAM}" --edge_target_entropy "${E_EDGE}" \
    --use_shape_shuffle \
    --use_cam_erasing --lambda_adv_erase "${L_ERASE}" --cam_erase_ratio "${ERASE_RATIO}" \
    --erase_k_max "${ERASE_K_MAX}" \
    --erase_conf_drop "${ERASE_CONF_DROP}" \
    --erase_conf_abs "${ERASE_CONF_ABS}" \
    --erase_start_conf "${ERASE_START_CONF}" \
    --erase_min_stage "${ERASE_MIN_STAGE}" \
    --erase_every "${ERASE_EVERY}" \
    --save_cam_vis --save_erased_cam \
    --output_dir "${OUT}"

echo ""
echo "완료. 확인:"
echo "  - 로그의 'AdvErase(...,hist=0:n0,1:n1,...)'로 샘플별 round 분포 확인"
echo "  - ${OUT}/stageX_.../cam/ (camoverlay=erase전, erased_camoverlay=erase후, mask)"
echo "  - cam/softcam_union_iter*.png와 로그 softA/bgR/bgL로 soft CAM 확인"
echo "  - loss_history_batch0000.txt 의 erase_rounds_* / erase_round_hist 컬럼"
