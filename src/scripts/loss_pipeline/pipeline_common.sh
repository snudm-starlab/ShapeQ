#!/usr/bin/env bash
# =============================================================================
# Loss ablation 풀 파이프라인 공통 설정  (생성 -> pickle -> QAT -> 정확도)
#
# 각 설정(full / no_tv / ...)을 독립 GPU에서 끝까지 돌린다:
#   [1] Stage1 생성 (resnet18 teacher, 랜덤 클래스, GEN_TOTAL장, loss 하나만 변경)
#   [2] PNG -> SynQ pickle 샤딩 (make_synq_pickle.py)
#   [3] 설정별 hocon 생성 (generateDataPath/dataPath 치환)
#   [4] Stage2 QAT (main_direct.py, W{QW}A{QA}) -> Best Top1 Accuracy
#
# 중요 통제:
#   - 생성 teacher = QAT 대상 모델 = resnet18 (일관성 필수)
#   - QAT 하이퍼파라미터는 전 설정 동일 (오직 '생성 데이터'만 다름)
#   - 설정 간 유일한 차이 = 생성 시 끈 loss 하나
# =============================================================================
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${SRC_DIR}"

# ---- 평가용 ImageNet 경로 (val/ 포함) ---------------------------------------
# 아래 기본값을 실제 서버 경로로 바꾸세요. 실행 시 env로 DATA_PATH를 넘기면 그게 우선합니다.
DATA_PATH="${DATA_PATH:-/root/kadap/MyDisk/tools/ide/data/01_imagenet}"   # <-- 필요시 수정 (config_imagenet.env 기준)
# 존재하지 않으면 조기 종료 (오타/placeholder 방치 방지)
[ -d "${DATA_PATH}" ] || {
    echo "[pipeline_common] DATA_PATH가 존재하지 않습니다: '${DATA_PATH}'"
    echo "  pipeline_common.sh의 DATA_PATH 기본값을 실제 ImageNet 경로(val/ 포함)로 수정하거나,"
    echo "  DATA_PATH=/your/imagenet 로 실행하세요."
    exit 1
}

# ---- 모델 / 데이터셋 (생성·QAT 공통, 반드시 일치) ---------------------------
MODEL="${MODEL:-resnet18}"          # 생성 teacher = QAT 모델
DATASET="${DATASET:-imagenet}"
NUM_CLASSES="${NUM_CLASSES:-1000}"
IMG_SIZE="${IMG_SIZE:-224}"

# ---- Stage1 생성 설정 (devops/config_imagenet.env 검증 recipe) --------------
GEN_TOTAL="${GEN_TOTAL:-5120}"      # SynQ 논문 image budget (줄이면 빠름)
GEN_BATCH="${GEN_BATCH:-64}"
GEN_LR="${GEN_LR:-0.05}"            # config: LR=0.05
SEED="${SEED:-0}"

# 생성기 = multi-stage 3-step. two-stage(56->224)는 factor 4라 불안정(config 주석).
# multistage 스크립트는 --resolutions/--iters_per_stage(CSV)를 받는다.
STAGES_RES="${STAGES_RES:-84,140,224}"
STAGES_ITERS="${STAGES_ITERS:-2500,2500,3500}"
TRANSITION_NOISE="${TRANSITION_NOISE:-0.02}"

# ---- baseline loss weights (working recipe; 각 설정은 하나만 0으로) ---------
L_ONEHOT="${L_ONEHOT:-0.5}"
L_BN="${L_BN:-1.0}"
L_TV="${L_TV:-0.5}"
L_CAM="${L_CAM:-0.5}"              # 생성기 기본값 (recipe는 명시 안 함 = default 사용)
L_CAMCOMPACT="${L_CAMCOMPACT:-0.5}"  # 생성기 기본값
L_EDGE="${L_EDGE:-0.1}"
L_L2="${L_L2:-0.05}"
L_SHAPE="${L_SHAPE:-0.3}"
E_CAM="${E_CAM:-3.2}"
E_EDGE="${E_EDGE:-7.5}"

# CAM-guided adversarial erasing (working recipe: 기본 ON)
USE_CAM_ERASING="${USE_CAM_ERASING:-true}"
L_ERASE="${L_ERASE:-0.05}"        # lambda_adv_erase
R_ERASE="${R_ERASE:-0.3}"         # cam_erase_ratio

# ---- pickle 패키징 ----------------------------------------------------------
PKL_PREFIX="${PKL_PREFIX:-synth}"
PKL_SHARDS="${PKL_SHARDS:-4}"

# ---- Stage2 QAT 설정 (전 설정 동일) -----------------------------------------
QW="${QW:-4}"
QA="${QA:-4}"
QAT_EPOCHS="${QAT_EPOCHS:-100}"     # imagenet_4bit.hocon tuned
QAT_BATCH="${QAT_BATCH:-128}"
QAT_LR_S="${QAT_LR_S:-0.0001}"      # imagenet_4bit.hocon tuned (1e-4)
QAT_NTHREADS="${QAT_NTHREADS:-16}"
# SynQ ImageNet fine-tune recipe (run_imagenet_finetune.sh / config_imagenet.env).
# argparse 기본값(ce=5, cam=200, d_zero=80)은 ImageNet에서 과다 → 발산.
QAT_LAMBDA_CE="${QAT_LAMBDA_CE:-0.5}"
QAT_LAMBDA_CAM="${QAT_LAMBDA_CAM:-50}"
QAT_LAMBDA_PERT="${QAT_LAMBDA_PERT:-0.3}"
QAT_D_ZERO="${QAT_D_ZERO:-8}"
QAT_TAU_SELCE="${QAT_TAU_SELCE:-0.5}"

# Candidate-screening mode.  It changes only the QAT runtime budget; the loss
# recipe and input data stay identical.  Full QAT remains the default.
PROXY_QAT="${PROXY_QAT:-0}"
PROXY_EPOCHS="${PROXY_EPOCHS:-15}"
PROXY_TRAIN_ITERS="${PROXY_TRAIN_ITERS:-200}"
PROXY_EVAL_INTERVAL="${PROXY_EVAL_INTERVAL:-0}"
QAT_RUNTIME_ARGS=()
case "${PROXY_QAT}" in
    0) ;;
    1)
        if (( PROXY_EPOCHS < 6 || PROXY_TRAIN_ITERS <= 0 || PROXY_EVAL_INTERVAL < 0 )); then
            echo "[pipeline_common] proxy는 epochs>=6, train_iters>0, eval_interval>=0 이여야 합니다."
            exit 2
        fi
        QAT_RUNTIME_ARGS=(
            --proxy_qat
            --proxy_epochs "${PROXY_EPOCHS}"
            --train_iters "${PROXY_TRAIN_ITERS}"
            --eval_interval "${PROXY_EVAL_INTERVAL}"
        )
        ;;
    *)
        echo "[pipeline_common] PROXY_QAT은 0 또는 1이어야 합니다."
        exit 2
        ;;
esac

# ---- 출력 루트 --------------------------------------------------------------
PIPE_ROOT="${PIPE_ROOT:-./outputs/loss_pipeline/${MODEL}_${DATASET}_W${QW}A${QA}_seed${SEED}}"

# =============================================================================
# 설정별 생성 loss 플래그
#   full/no_*: 어떤 loss 하나만 0(또는 shape off). 나머지는 base 값.
# =============================================================================
gen_loss_flags () {
    case "$1" in
        full)          echo "--use_shape_shuffle" ;;
        no_tv)         echo "--use_shape_shuffle --lambda_tv 0" ;;
        no_edge)       echo "--use_shape_shuffle --lambda_edge 0" ;;
        no_cam)        echo "--use_shape_shuffle --lambda_cam 0" ;;
        no_shape)      echo "" ;;                              # shape shuffle 미사용
        no_camcompact) echo "--use_shape_shuffle --lambda_cam_compact 0" ;;
        *)             echo "__ERR__" ;;
    esac
}

# =============================================================================
# 설정별 hocon 작성
#   $1 hocon 경로   $2 generateDataPath(prefix)   $3 generateLabelPath(prefix)
# =============================================================================
write_hocon () {
    local hocon="$1"; local gdp="$2"; local glp="$3"
    cat > "${hocon}" <<EOF
#  ------------ General options ----------------------------------------
model_name = ${MODEL}
generateDataPath = "${gdp}"
generateLabelPath = "${glp}"
dataPath = "${DATA_PATH}"
dataset = "${DATASET}"

# ------------- Data options -------------------------------------------
nThreads = ${QAT_NTHREADS}

# ---------- Optimization options --------------------------------------
nEpochs = ${QAT_EPOCHS}
batchSize = ${QAT_BATCH}
momentum = 0.9
weightDecay = 1e-4
opt_type = "SGD"

lr_S = ${QAT_LR_S}
lrPolicy_S = "multi_step"
step_S = [30, 50, 70]
decayRate_S = 0.1

# ---------- Model options ---------------------------------------------
nClasses = ${NUM_CLASSES}

# ---------- Quantization options --------------------------------------
qw = ${QW}
qa = ${QA}

# ----------KD options -------------------------------------------------
temperature = 20
alpha = 20

# ----------Generator options ------------------------------------------
latent_dim = 100
img_size = ${IMG_SIZE}
channels = 3

lr_G = 0.001
lrPolicy_G = "multi_step"
step_G = [30, 50, 70]
decayRate_G = 0.1
b1 = 0.5
b2 = 0.999

# ----------- parameter ------------------------------------------------
lam = 2000
eps = 0.01
EOF
}
