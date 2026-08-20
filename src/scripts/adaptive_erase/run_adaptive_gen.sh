#!/usr/bin/env bash
# =============================================================================
# Adaptive multi-erase (confidence-gated cascade) 생성 실험 — 경량/시각화용.
#
# 별도 파일 shapeq_adaptive_erase.py (원본 비침습 subclass) 를 실행한다.
# 원본 shapeq_coarse2fine_multistage.py 는 '단일 erase'로 그대로 남아있으므로,
# 같은 --seed 로 두 스크립트를 돌리면 단일 vs adaptive A/B 가 된다.
#
# 목적: QAT까지 가기 전에, cascade가 실제로 동작하는지 눈으로 확인.
#   - 로그의 'AdvErasexK' 에서 K(=round 수)가 이미지 배치마다 적응적으로 변하는지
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

MODEL="${MODEL:-resnet50}"
DATASET="${DATASET:-imagenet}"
# TARGET_CLASS="${TARGET_CLASS:-281}"   # tabby cat (눈 뚜렷 → cascade 관찰 용이)
TARGET_CLASS="${TARGET_CLASS:-7}"
BATCH="${BATCH:-64}"
TOTAL="${TOTAL:-64}"
SEED="${SEED:-2}"
GPU="${GPU:-0}"

# multi-stage recipe (config_imagenet.env 기준)
STAGES_RES="${STAGES_RES:-84,140,224}"
STAGES_ITERS="${STAGES_ITERS:-2500,2500,3500}"   # 시각화용으로 약간 축소 (원본 2500/2500/3500)
LR="${LR:-0.02}"
BN_PATIENCE="${BN_PATIENCE:-300}"   # 0 disables BN-loss early stopping

# base loss (working recipe)
L_ONEHOT="${L_ONEHOT:-0.3}"; L_BN="${L_BN:-1.0}"; L_TV="${L_TV:-0.3}"
L_L2="${L_L2:-0.5}"; L_EDGE="${L_EDGE:-0.3}"; L_SHAPE="${L_SHAPE:-0.6}"
E_CAM="${E_CAM:-3.0}"; E_EDGE="${E_EDGE:-8.7}"
# local shape 레버 (이전엔 인자 자체가 없어 엔진 기본값 0.5/4 가 숨어있었음)
L_CAM_COMPACT="${L_CAM_COMPACT:-0.5}"   # 0.5(기본)=단일 blob 강제 → 0.1 로 완화(0=off)
PATCH="${PATCH:-32}"                     # patch-shuffle 크기. 4=너무 잘아 전역만 압박, 8~16=part-level

# ---- Adaptive multi-erase 파라미터 ----
L_ERASE="${L_ERASE:-0.03}"          # lambda_adv_erase
ERASE_RATIO="${ERASE_RATIO:-0.2}"   # round당 추가 마스킹 비율 (3 round ≈ 0.6)
ERASE_K_MAX="${ERASE_K_MAX:-3}"
ERASE_CONF_DROP="${ERASE_CONF_DROP:-0.6}"
ERASE_CONF_ABS="${ERASE_CONF_ABS:-0.1}"
ERASE_START_CONF="${ERASE_START_CONF:-0.3}"   # 객체 형성 전 조기 erase 방지
ERASE_MIN_STAGE="${ERASE_MIN_STAGE:-1}"       # stage0(coarse 84) 배제
ERASE_EVERY="${ERASE_EVERY:-1}"               # 시각화용 매 iter (비용 크면 ↑)

OUT="${OUT:-./outputs/adaptive_erase/${MODEL}_cls${TARGET_CLASS}_seed${SEED}_LR${LR}_patch${PATCH}_ER${ERASE_RATIO}_CAM_COMPACT${L_CAM_COMPACT}}"

echo "=============================================================="
echo "  Adaptive multi-erase 생성 실험"
echo "  stages=${STAGES_RES} iters=${STAGES_ITERS}  class=${TARGET_CLASS}"
echo "  lr=${LR} bn_patience=${BN_PATIENCE}"
echo "  shape=${L_SHAPE} patch=${PATCH} cam_compact=${L_CAM_COMPACT} edge=${L_EDGE}/E${E_EDGE} tv=${L_TV}"
echo "  k_max=${ERASE_K_MAX} conf_drop=${ERASE_CONF_DROP} conf_abs=${ERASE_CONF_ABS}"
echo "  start_conf=${ERASE_START_CONF} min_stage=${ERASE_MIN_STAGE} every=${ERASE_EVERY}"
echo "  out=${OUT}"
echo "=============================================================="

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
    --lambda_cam_compact "${L_CAM_COMPACT}" --patch_size "${PATCH}" \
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
echo "  - 로그의 'AdvErasexK' 에서 K(round 수)가 iter/배치마다 변하는지"
echo "  - ${OUT}/stageX_.../cam/ (camoverlay=erase전, erased_camoverlay=erase후, mask)"
echo "  - loss_history_batch0000.txt 의 마지막 컬럼(erase_rounds는 stage_update 반환에 포함)"
