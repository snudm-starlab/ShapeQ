#!/usr/bin/env bash
# =============================================================================
# 생성([1])을 건너뛰고, 이미 만들어진 이미지로 pickle -> hocon -> QAT 만 수행.
#
# 사용: bash run_qat_only.sh <setting> <gpu_id>
#   setting ∈ { full, no_tv, no_edge, no_cam, no_shape, no_camcompact }
#   gpu_id  : 이 파이프라인이 점유할 단일 GPU 번호
#
# env override:
#   IMAGE_ROOT=/path/to/pngs   생성 이미지 디렉터리 강제 지정
#                              (기본: ${PIPE_ROOT}/<setting>/gen/final,
#                               없으면 .../gen 로 자동 폴백)
#   SKIP_PICKLE=1              pickle 이 이미 있으면 [2] 단계 생략
#   PKL_DIR_OVERRIDE=/path     pickle 출력/입력 디렉터리 강제 지정
#   PROXY_QAT=1                15 epoch proxy QAT + 마지막 validation 1회
#   PROXY_EPOCHS=15            proxy의 총 epoch (warm-up 4 epoch 포함)
#   PROXY_TRAIN_ITERS=200      epoch당 update 수
#
# 예)
#   DATA_PATH=/your/imagenet bash scripts/loss_pipeline/run_qat_only.sh full 0
#   DATA_PATH=/your/imagenet SKIP_PICKLE=1 \
#     bash scripts/loss_pipeline/run_qat_only.sh no_tv 1
# =============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/pipeline_common.sh"

SETTING="${1:?setting 필요 (full/no_tv/...)}"
GPU="${2:?gpu_id 필요}"

if [ "$(gen_loss_flags "${SETTING}")" = "__ERR__" ]; then
    echo "unknown setting: ${SETTING}"; exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
MASTER_PORT=$((29500 + GPU))

SET_ROOT="${PIPE_ROOT}/${SETTING}"
GEN_OUT="${SET_ROOT}/gen"
PKL_DIR="${PKL_DIR_OVERRIDE:-${SET_ROOT}/pickle}"
HOCON="${SET_ROOT}/config.hocon"
GDP="${PKL_DIR}/${PKL_PREFIX}_data_shard"
GLP="${PKL_DIR}/${PKL_PREFIX}_label_shard"
mkdir -p "${SET_ROOT}"

# ---- 이미지 디렉터리 결정 ---------------------------------------------------
if [ -n "${IMAGE_ROOT:-}" ]; then
    IMG_ROOT="${IMAGE_ROOT}"
elif [ -d "${GEN_OUT}/final" ]; then
    IMG_ROOT="${GEN_OUT}/final"
elif [ -d "${GEN_OUT}" ]; then
    IMG_ROOT="${GEN_OUT}"
else
    echo "[run_qat_only] 생성 이미지 디렉터리를 찾을 수 없습니다."
    echo "  기대 경로: ${GEN_OUT}/final"
    echo "  IMAGE_ROOT=/path/to/pngs 로 직접 지정하세요."
    exit 1
fi

echo "################################################################"
echo "#  [${SETTING}]  GPU=${GPU}  port=${MASTER_PORT}   (생성 단계 skip)"
echo "#  images: ${IMG_ROOT}"
echo "#  pickle: ${PKL_DIR}"
echo "################################################################"

# ---------------------------------------------------------------------------
# [2] PNG -> SynQ pickle 샤딩
# ---------------------------------------------------------------------------
NEED_PICKLE=1
if [ "${SKIP_PICKLE:-0}" = "1" ] && [ -f "${GDP}1.pickle" ] && [ -f "${GLP}1.pickle" ]; then
    NEED_PICKLE=0
fi

if [ "${NEED_PICKLE}" = "1" ]; then
    N_IMG=$(find "${IMG_ROOT}" -type f \
        \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) | wc -l | tr -d ' ')
    echo ">>> [2/3] pickle 패키징 ($(date '+%F %T'))  이미지 ${N_IMG}장"
    [ "${N_IMG}" -gt 0 ] || { echo "이미지가 0장입니다: ${IMG_ROOT}"; exit 1; }

    python -u make_synq_pickle.py \
        --image_root "${IMG_ROOT}" \
        --output_dir "${PKL_DIR}" \
        --prefix "${PKL_PREFIX}" \
        --dataset "${DATASET}" \
        --shards "${PKL_SHARDS}" \
        --size "${IMG_SIZE}"
else
    echo ">>> [2/3] pickle 이미 존재 -> skip (${GDP}*.pickle)"
fi

# ---------------------------------------------------------------------------
# [3] 설정별 hocon 작성
# ---------------------------------------------------------------------------
echo ">>> hocon 작성: ${HOCON}"
write_hocon "${HOCON}" "${GDP}" "${GLP}"

# ---------------------------------------------------------------------------
# [4] Stage2 QAT
# ---------------------------------------------------------------------------
echo ">>> [3/3] QAT 시작 ($(date '+%F %T'))"
if [ "${PROXY_QAT}" = "1" ]; then
    echo ">>> proxy: epochs=${PROXY_EPOCHS}, train_iters=${PROXY_TRAIN_ITERS}, eval_interval=${PROXY_EVAL_INTERVAL}"
fi
torchrun --nproc_per_node 1 --master_port "${MASTER_PORT}" \
    main_direct.py \
    --conf_path "${HOCON}" \
    --lambda_ce "${QAT_LAMBDA_CE}" \
    --lambda_cam "${QAT_LAMBDA_CAM}" \
    --lambda_pert "${QAT_LAMBDA_PERT}" \
    --d_zero "${QAT_D_ZERO}" \
    --tau_selce "${QAT_TAU_SELCE}" \
    "${QAT_RUNTIME_ARGS[@]}"

echo ">>> [${SETTING}] QAT 완료 ($(date '+%F %T'))"
echo ">>> 정확도: log/${MODEL}_${DATASET}/ 아래 train_test.log 및 이 로그의 'Top1 Accuracy' 참조"
