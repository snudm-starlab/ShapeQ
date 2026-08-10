#!/usr/bin/env bash
# =============================================================================
# Loss pruning ablation 공통 설정
#
# docs/loss_redundancy_analysis.md 의 검증 계획(표 0~5)을 실행한다.
# 목적: 어떤 loss가 중복/잉여인지 one-at-a-time으로 끄면서 확인.
#
# 통제 원칙(erasing A/B 실험과 동일):
#   - 모든 run이 같은 seed·클래스·stage 설정을 공유 (_common.sh 한 곳에서 정의)
#   - 각 run은 loss weight '하나'만 다르게 (또는 shape on/off)
#   - erasing은 전 run OFF (응집/smooth loss의 순수 중복성만 보기 위함;
#     "확산" force가 CAM entropy 판독을 흐리지 않게)
#
# 모든 값은 환경변수로 override 가능.
# =============================================================================
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${SRC_DIR}"

# ---- 모델 / 데이터셋 / 통제 변수 --------------------------------------------
MODEL="${MODEL:-resnet50}"
DATASET="${DATASET:-imagenet}"
TARGET_CLASS="${TARGET_CLASS:-281}"   # tabby cat
BATCH="${BATCH:-8}"
TOTAL="${TOTAL:-8}"
SEED="${SEED:-0}"

# ---- stage / 최적화 ---------------------------------------------------------
COARSE_RES="${COARSE_RES:-56}"
COARSE_ITERS="${COARSE_ITERS:-2000}"
FINE_ITERS="${FINE_ITERS:-2500}"
TRANSITION_NOISE="${TRANSITION_NOISE:-0.02}"
LR="${LR:-0.02}"

# ---- baseline loss weights (full 설정 기준값) -------------------------------
# 각 ablation run은 이 중 '하나'만 0으로 override (또는 shape off).
L_ONEHOT="${L_ONEHOT:-0.5}"
L_BN="${L_BN:-1.0}"
L_TV="${L_TV:-0.3}"
L_CAM="${L_CAM:-0.5}"           # cam (entropy margin)
L_CAMCOMPACT="${L_CAMCOMPACT:-0.5}"  # cam_compact (variance)
L_EDGE="${L_EDGE:-0.5}"
L_L2="${L_L2:-0.5}"
L_SHAPE="${L_SHAPE:-1.0}"
E_CAM="${E_CAM:-3.0}"
E_EDGE="${E_EDGE:-8.7}"

VIS_INTERVAL="${VIS_INTERVAL:-100}"

EXP_ROOT="${EXP_ROOT:-./outputs/loss_ablation/${MODEL}_cls${TARGET_CLASS}_seed${SEED}}"

# =============================================================================
# 공통 실행 함수
#   $1        : 출력 하위 디렉토리명 (full / no_tv / ...)
#   $2        : shape shuffle on|off
#   $3 이후   : loss weight override (예: --lambda_tv 0)
# =============================================================================
run_ablation () {
    local name="$1"; shift
    local shape="$1"; shift
    local shape_flag=""
    [ "${shape}" = "on" ] && shape_flag="--use_shape_shuffle"

    echo "=============================================================="
    echo "  [loss ablation] run = ${name}  (shape=${shape})"
    echo "  override    = $*"
    echo "  output      = ${EXP_ROOT}/${name}"
    echo "=============================================================="

    # base 값들을 먼저 주고, override($@)를 뒤에 붙여 argparse가 마지막 값을 취하게 함
    python -u shapeq_coarse2fine_twostage.py \
        --model_name "${MODEL}" \
        --dataset "${DATASET}" \
        --target_class "${TARGET_CLASS}" \
        --batch_size "${BATCH}" \
        --total_images "${TOTAL}" \
        --seed "${SEED}" \
        --lr "${LR}" \
        --coarse_resolution "${COARSE_RES}" \
        --coarse_iters "${COARSE_ITERS}" \
        --fine_iters "${FINE_ITERS}" \
        --stage_transition_noise "${TRANSITION_NOISE}" \
        --lambda_onehot "${L_ONEHOT}" \
        --lambda_bn "${L_BN}" \
        --lambda_tv "${L_TV}" \
        --lambda_cam "${L_CAM}" \
        --lambda_cam_compact "${L_CAMCOMPACT}" \
        --lambda_edge "${L_EDGE}" \
        --lambda_l2 "${L_L2}" \
        --lambda_shape "${L_SHAPE}" \
        ${shape_flag} \
        --cam_target_entropy "${E_CAM}" \
        --edge_target_entropy "${E_EDGE}" \
        --vis_interval "${VIS_INTERVAL}" \
        --save_cam_vis \
        --output_dir "${EXP_ROOT}/${name}" \
        "$@"
}
