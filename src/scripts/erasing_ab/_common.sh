#!/usr/bin/env bash
# =============================================================================
# erasing A/B 실험 공통 설정
#
# run_no_erase.sh / run_with_erase.sh 가 이 파일을 source 한다.
# 두 run의 유일한 차이는 `--use_cam_erasing` 플래그뿐이며,
# 그 외 모든 하이퍼파라미터/seed는 여기서 한 번만 정의해 공유한다.
#   → "erasing을 제외한 모든 조건 통일"을 코드 레벨에서 보장.
#
# 모든 값은 환경변수로 override 가능. 예:
#   TARGET_CLASS=207 SEED=1 bash run_with_erase.sh   # 207 = golden retriever
# =============================================================================
set -euo pipefail

# 이 스크립트(=src/scripts/erasing_ab/) 기준으로 src 루트를 찾아 이동
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${SRC_DIR}"

# ---- 모델 / 데이터셋 ---------------------------------------------------------
MODEL="${MODEL:-resnet50}"
DATASET="${DATASET:-imagenet}"

# ---- 실험 통제 변수 ---------------------------------------------------------
TARGET_CLASS="${TARGET_CLASS:-7}"   # ImageNet 281 = tabby cat (눈이 뚜렷 → erasing 효과 관찰 용이)
BATCH="${BATCH:-128}"                    # 같은 클래스 8장을 grid로 보며 경향성 확인
TOTAL="${TOTAL:-128}"                    # 1 batch
SEED="${SEED:-0}"                      # 두 run 동일 seed → 초기 latent/jitter 동일

# ---- stage 모드 -------------------------------------------------------------
# STAGE_MODE=twostage  : coarse 1 + fine 1 (COARSE_RES/COARSE_ITERS/FINE_ITERS)
# STAGE_MODE=multistage: N-stage (RESOLUTIONS/ITERS_PER_STAGE, CSV)
STAGE_MODE="${STAGE_MODE:-multistage}"

# ---- stage / iteration : twostage용 -----------------------------------------
COARSE_RES="${COARSE_RES:-56}"
COARSE_ITERS="${COARSE_ITERS:-2000}"
FINE_ITERS="${FINE_ITERS:-2500}"

# ---- stage / iteration : multistage용 (CSV) ---------------------------------
RESOLUTIONS="${RESOLUTIONS:-28,56,112,224}"
ITERS_PER_STAGE="${ITERS_PER_STAGE:-1500,2000,2500,3000}"

TRANSITION_NOISE="${TRANSITION_NOISE:-0.02}"

# ---- 최적화 -----------------------------------------------------------------
LR="${LR:-0.02}"

# ---- loss weights (run_twostage_imagenet.sh 기준) ---------------------------
L_ONEHOT="${L_ONEHOT:-0.5}"
L_TV="${L_TV:-0.3}"
L_L2="${L_L2:-0.5}"
L_EDGE="${L_EDGE:-0.5}"
E_CAM="${E_CAM:-3.0}"
E_EDGE="${E_EDGE:-8.7}"

# erasing 관련 (with_erase run에서만 --use_cam_erasing로 활성화)
L_ERASE="${L_ERASE:-0.1}"
R_ERASE="${R_ERASE:-0.1}"

# ---- shape shuffle ----------------------------------------------------------
# 기본 OFF: erasing의 "순수" 효과를 보기 위해 다른 completeness 유도 loss를 끈다.
# 둘 다 켜고 싶으면 USE_SHAPE_SHUFFLE=1 로 실행 (두 run 모두 동일 적용).
USE_SHAPE_SHUFFLE="${USE_SHAPE_SHUFFLE:-0}"
SHAPE_FLAG=""
if [ "${USE_SHAPE_SHUFFLE}" = "1" ]; then
    SHAPE_FLAG="--use_shape_shuffle"
fi

# ---- 시각화 -----------------------------------------------------------------
VIS_INTERVAL="${VIS_INTERVAL:-100}"   # CAM heatmap 저장 주기
CAM_VIS_ALPHA="${CAM_VIS_ALPHA:-0.5}"

# ---- 출력 루트 --------------------------------------------------------------
EXP_ROOT="${EXP_ROOT:-./outputs/erasing_ab/${MODEL}_cls${TARGET_CLASS}_seed${SEED}_${STAGE_MODE}}"

# =============================================================================
# 공통 실행 함수
#   $1            : 출력 하위 디렉토리명 (no_erase / with_erase)
#   $2 이후(...)  : run별 추가 플래그 (with_erase의 --use_cam_erasing)
# =============================================================================
run_shapeq_ab () {
    local out_subdir="$1"; shift
    echo "=============================================================="
    echo "  [erasing A/B] run = ${out_subdir}"
    echo "  output = ${EXP_ROOT}/${out_subdir}"
    echo "  extra flags = $*"
    echo "=============================================================="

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
        --lambda_tv "${L_TV}" \
        --lambda_l2 "${L_L2}" \
        --lambda_edge "${L_EDGE}" \
        --cam_target_entropy "${E_CAM}" \
        --edge_target_entropy "${E_EDGE}" \
        --lambda_adv_erase "${L_ERASE}" \
        --cam_erase_ratio "${R_ERASE}" \
        ${SHAPE_FLAG} \
        --vis_interval "${VIS_INTERVAL}" \
        --save_cam_vis \
        --cam_vis_alpha "${CAM_VIS_ALPHA}" \
        --output_dir "${EXP_ROOT}/${out_subdir}" \
        "$@"
}

# =============================================================================
# Paired 실행 함수 (권장): 한 프로세스에서 no_erase/with_erase를 lockstep 비교.
#   같은 초기 latent + 같은 RNG로 두 latent를 동시 최적화 → 객체 위치가 일치.
#   결과는 ${EXP_ROOT}/no_erase , ${EXP_ROOT}/with_erase 로 저장됨.
#   (--use_cam_erasing는 내부에서 branch별로 강제되므로 넘기지 않는다)
# =============================================================================
run_shapeq_paired () {
    # stage 모드에 따라 stage 지정 플래그를 다르게 구성
    local stage_flags
    if [ "${STAGE_MODE}" = "multistage" ]; then
        stage_flags="--resolutions ${RESOLUTIONS} --iters_per_stage ${ITERS_PER_STAGE}"
    else
        stage_flags="--coarse_resolution ${COARSE_RES} --coarse_iters ${COARSE_ITERS} --fine_iters ${FINE_ITERS}"
    fi

    echo "=============================================================="
    echo "  [erasing A/B PAIRED] 한 프로세스 lockstep 비교 (stage_mode=${STAGE_MODE})"
    echo "  stage flags = ${stage_flags}"
    echo "  output = ${EXP_ROOT}/{no_erase,with_erase}"
    echo "=============================================================="

    python -u shapeq_paired_erasing.py \
        --stage_mode "${STAGE_MODE}" \
        --model_name "${MODEL}" \
        --dataset "${DATASET}" \
        --target_class "${TARGET_CLASS}" \
        --batch_size "${BATCH}" \
        --total_images "${TOTAL}" \
        --seed "${SEED}" \
        --lr "${LR}" \
        ${stage_flags} \
        --stage_transition_noise "${TRANSITION_NOISE}" \
        --lambda_onehot "${L_ONEHOT}" \
        --lambda_tv "${L_TV}" \
        --lambda_l2 "${L_L2}" \
        --lambda_edge "${L_EDGE}" \
        --cam_target_entropy "${E_CAM}" \
        --edge_target_entropy "${E_EDGE}" \
        --lambda_adv_erase "${L_ERASE}" \
        --cam_erase_ratio "${R_ERASE}" \
        ${SHAPE_FLAG} \
        --vis_interval "${VIS_INTERVAL}" \
        --save_cam_vis \
        --cam_vis_alpha "${CAM_VIS_ALPHA}" \
        --output_dir "${EXP_ROOT}" \
        "$@"
}
