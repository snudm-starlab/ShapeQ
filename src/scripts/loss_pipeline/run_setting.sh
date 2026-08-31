#!/usr/bin/env bash
# =============================================================================
# 한 설정을 한 GPU에서 끝까지: 생성 -> pickle -> QAT -> 정확도
#
# 사용: bash run_setting.sh <setting> <gpu_id>
#   setting ∈ { full, no_tv, no_edge, no_cam, no_shape, no_camcompact }
#   gpu_id  : 이 파이프라인이 점유할 단일 GPU 번호
#
# 보통은 launch_all.sh 가 이 스크립트를 GPU별 background로 띄운다.
# =============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/pipeline_common.sh"

SETTING="${1:?setting 필요 (full/no_tv/...)}"
GPU="${2:?gpu_id 필요}"

FLAGS="$(gen_loss_flags "${SETTING}")"
if [ "${FLAGS}" = "__ERR__" ]; then
    echo "unknown setting: ${SETTING}"; exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU}"
MASTER_PORT=$((29500 + GPU))   # 설정별 고유 포트 (torchrun 충돌 방지)

SET_ROOT="${PIPE_ROOT}/${SETTING}"
GEN_OUT="${SET_ROOT}/gen"
PKL_DIR="${SET_ROOT}/pickle"
HOCON="${SET_ROOT}/config.hocon"
GDP="${PKL_DIR}/${PKL_PREFIX}_data_shard"     # main_direct가 +'{i}.pickle' 붙임
GLP="${PKL_DIR}/${PKL_PREFIX}_label_shard"
mkdir -p "${SET_ROOT}"

echo "################################################################"
echo "#  [${SETTING}]  GPU=${GPU}  port=${MASTER_PORT}"
echo "#  gen loss flags: ${FLAGS:-<none/shape off>}"
echo "#  root: ${SET_ROOT}"
echo "################################################################"

# ---------------------------------------------------------------------------
# [1] Stage1 생성 — multi-stage(84,140,224) recipe, 랜덤 클래스(1000), erasing ON
#     base loss + 설정 override(FLAGS: shape on/off + 해당 loss 0)
# ---------------------------------------------------------------------------
ERASE_FLAGS=""
case "${USE_CAM_ERASING,,}" in true|1|yes) ERASE_FLAGS="--use_cam_erasing" ;; esac

echo ">>> [1/4] 생성 시작 ($(date '+%F %T'))  stages=${STAGES_RES} iters=${STAGES_ITERS}"
python -u shapeq_coarse2fine_multistage.py \
    --model_name "${MODEL}" \
    --dataset "${DATASET}" \
    --target_class -1 \
    --batch_size "${GEN_BATCH}" \
    --total_images "${GEN_TOTAL}" \
    --seed "${SEED}" \
    --lr "${GEN_LR}" \
    --resolutions "${STAGES_RES}" \
    --iters_per_stage "${STAGES_ITERS}" \
    --stage_transition_noise "${TRANSITION_NOISE}" \
    --lambda_onehot "${L_ONEHOT}" \
    --lambda_bn "${L_BN}" \
    --lambda_tv "${L_TV}" \
    --lambda_cam "${L_CAM}" \
    --lambda_cam_compact "${L_CAMCOMPACT}" \
    --lambda_edge "${L_EDGE}" \
    --lambda_l2 "${L_L2}" \
    --lambda_shape "${L_SHAPE}" \
    --cam_target_entropy "${E_CAM}" \
    --edge_target_entropy "${E_EDGE}" \
    --lambda_adv_erase "${L_ERASE}" \
    --cam_erase_ratio "${R_ERASE}" \
    ${ERASE_FLAGS} \
    --output_dir "${GEN_OUT}" \
    ${FLAGS}

# ---------------------------------------------------------------------------
# [2] PNG -> SynQ pickle 샤딩
# ---------------------------------------------------------------------------
echo ">>> [2/4] pickle 패키징 ($(date '+%F %T'))"
python -u make_synq_pickle.py \
    --image_root "${GEN_OUT}/final" \
    --output_dir "${PKL_DIR}" \
    --prefix "${PKL_PREFIX}" \
    --dataset "${DATASET}" \
    --shards "${PKL_SHARDS}" \
    --size "${IMG_SIZE}"

# ---------------------------------------------------------------------------
# [3] 설정별 hocon 작성
# ---------------------------------------------------------------------------
echo ">>> [3/4] hocon 작성: ${HOCON}"
write_hocon "${HOCON}" "${GDP}" "${GLP}"

# ---------------------------------------------------------------------------
# [4] Stage2 QAT  (단일 GPU, 고유 포트)
# ---------------------------------------------------------------------------
echo ">>> [4/4] QAT 시작 ($(date '+%F %T'))"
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

echo ">>> [${SETTING}] 완료 ($(date '+%F %T'))"
echo ">>> 정확도: log/${MODEL}_${DATASET}/ 아래 train_test.log 및 이 로그의 'Top1 Accuracy' 참조"
