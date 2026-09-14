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
# ImageNet/CIFAR recipe를 dataset profile로 분리한다. 값은 env로 override 가능.
# CIFAR-100 example:
#   DATASET=cifar100 TEACHER_CHECKPOINT=/path/to/resnet34.pth \
#   bash scripts/adaptive_erase/run_adaptive_gen.sh
# =============================================================================
set -euo pipefail
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while [ "${SRC_DIR}" != "/" ] && [ ! -f "${SRC_DIR}/shapeq_adaptive_erase.py" ]; do
    SRC_DIR="$(dirname "${SRC_DIR}")"
done
[ -f "${SRC_DIR}/shapeq_adaptive_erase.py" ] || SRC_DIR="$(pwd)"
cd "${SRC_DIR}"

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
    cifar100)
        PROFILE_MODEL="resnet34_cifar100"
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
    cifar10)
        PROFILE_MODEL="resnet20_cifar10"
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
        echo "DATASET은 imagenet, cifar100, cifar10 중 하나여야 합니다." >&2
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

# dataset별 multi-stage recipe
STAGES_RES="${STAGES_RES:-${PROFILE_STAGES_RES}}"
STAGES_ITERS="${STAGES_ITERS:-${PROFILE_STAGES_ITERS}}"
LR="${LR:-${PROFILE_LR}}"
BN_PATIENCE="${BN_PATIENCE:-0}"   # 0 disables BN-loss early stopping
# stage 전환 시 주입하는 노이즈 크기. 키우면 같은 recipe/class라도
# stage마다 최종 이미지가 더 갈라져서 고정된 이미지 예산 안에서 다양성을 늘리는 데 쓸 수 있다.
STAGE_TRANSITION_NOISE="${STAGE_TRANSITION_NOISE:-0.02}"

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
SOFT_CAM_DILATION="${SOFT_CAM_DILATION:-${PROFILE_SOFT_CAM_DILATION}}"
SOFT_CAM_EMA="${SOFT_CAM_EMA:-0.8}"
# 우선 metric-only. 충돌 확인 후 0보다 크게 설정해 외부 edge를 억제한다.
EDGE_BG_WEIGHT="${EDGE_BG_WEIGHT:-0.0}"
EDGE_BG_MAX_RATIO="${EDGE_BG_MAX_RATIO:-0.65}"
L_CAM="${L_CAM:-0.0}"   # entropy loss; fixed-area 실험에서는 off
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
# local shape 레버 (이전엔 인자 자체가 없어 엔진 기본값 0.5/4 가 숨어있었음)
L_CAM_COMPACT="${L_CAM_COMPACT:-0.1}"   # 과도한 CAM collapse를 피하도록 완화
PATCH="${PATCH:-${PROFILE_PATCH}}"         # dataset 해상도에 맞는 part-level patch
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

# ResNet-18 QAT의 RandomResizedCrop gap을 줄이는 optional objective.
# 기본 0이므로 기존 ResNet-50 및 기존 invocation은 변경되지 않는다.
L_CROP_CONSISTENCY="${L_CROP_CONSISTENCY:-0}"
CROP_CONSISTENCY_MIN_STAGE="${CROP_CONSISTENCY_MIN_STAGE:-0}"
CROP_CONSISTENCY_WARMUP_ITERS="${CROP_CONSISTENCY_WARMUP_ITERS:-0}"
CROP_CONSISTENCY_RAMP_ITERS="${CROP_CONSISTENCY_RAMP_ITERS:-0}"
CROP_CONSISTENCY_EVERY="${CROP_CONSISTENCY_EVERY:-1}"
CROP_CONSISTENCY_SCALE_MIN="${CROP_CONSISTENCY_SCALE_MIN:-0.5}"
CROP_CONSISTENCY_SCALE_MAX="${CROP_CONSISTENCY_SCALE_MAX:-1.0}"
CROP_CONSISTENCY_TEMPERATURE="${CROP_CONSISTENCY_TEMPERATURE:-1.0}"
CROP_CONSISTENCY_START_CONF="${CROP_CONSISTENCY_START_CONF:-0.3}"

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

# 재현 가능한 구조 실험 preset. preset 1/2/4는 이전 A/B 재현용이고,
# preset 5는 whole-part composition, preset 6은 CAM seed-grow-refine 실험이다.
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
    # preset 2는 detached clean CAM이 선택한 macro-patch만
    # 샘플별로 섞고, background는 그대로 둔 채 clean 대비 margin drop을 본다.
    L_EDGE=0
    SOFT_CAM_EDGE=0
    L_SHAPE=0.05
    PATCH="${PRESET2_PATCH:-${PROFILE_FOREGROUND_PATCH}}"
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
elif [[ "${STRUCTURAL_PRESET}" == "4" ]]; then
    # preset 4: dataset profile의 low-pass view를 iteration마다 순환한다.
    # 고정 해상도 하나에만 맞춘 coarse shortcut을 줄이면서 iteration당
    # 추가 teacher forward는 하나로 유지한다.
    L_EDGE=0
    SOFT_CAM_EDGE=0
    L_SHAPE=0.05
    SHAPE_LOSS_MODE=multiscale_lowpass_margin
    SHAPE_MARGIN=1.0
    SHAPE_START_CONF=0.3
    SHAPE_LOWPASS_SIZES="${PRESET4_LOWPASS_SIZES:-${PROFILE_LOWPASS_SIZES}}"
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
elif [[ "${STRUCTURAL_PRESET}" == "5" ]]; then
    # Whole-Part Composition:
    # whole image만 강하게 분류되고 strongest CAM part 하나 또는 spatial
    # arrangement를 깨뜨린 view만으로는 같은 증거가 유지되지 않게 한다.
    # erase는 남은 part도 target이 되도록 요구하여 이 objective와 반대이므로
    # 첫 검증에서는 명시적으로 끈다.
    L_EDGE=0
    SOFT_CAM_EDGE=0
    L_SHAPE=0.05
    SHAPE_LOSS_MODE=composition_margin
    SHAPE_START_CONF=0.3
    SHAPE_GRID_SIZE="${PRESET5_GRID_SIZE:-${PROFILE_GRID_SIZE}}"
    SHAPE_PART_GAP=1.0
    SHAPE_BROKEN_GAP=1.0
    SHAPE_MIN_STAGE=0
    SHAPE_WARMUP_ITERS=0
    SHAPE_RAMP_ITERS=300
    SHAPE_RAMP_ONCE=1
    L_ERASE=0
    CAM_AREA_WARMUP_ITERS=100
    CAM_AREA_RAMP_ITERS=400
elif [[ "${STRUCTURAL_PRESET}" == "6" ]]; then
    # CAM seed -> grow -> refine:
    # Stage 0에서는 compactness만으로 seed를 만들고, Stage 1부터 area
    # target band 자체를 seed band에서 최종 band로 이동시켜 확장한다.
    # 마지막 stage에서 면적·분류·연결성이 안정되면 CAM-area와
    # compactness를 함께 끄고 base objective로 refinement한다.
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
elif [[ "${STRUCTURAL_PRESET}" != "0" ]]; then
    echo "STRUCTURAL_PRESET은 0, 1, 2, 4, 5, 6 중 하나여야 합니다." >&2
    exit 2
fi

# Exact no-shape control: preset이 설정한 다른 값은 건드리지 않고 기존
# shape branch만 끈다.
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
echo "  dataset=${DATASET} model=${MODEL} teacher_checkpoint=${TEACHER_CHECKPOINT:-auto}"
echo "  structural_preset=${STRUCTURAL_PRESET}"
echo "  no_shape_control=${NO_SHAPE_CONTROL} (1이면 preset의 shape branch만 비활성화)"
echo "  stages=${STAGES_RES} iters=${STAGES_ITERS}  class=${TARGET_CLASS}"
echo "  batch=${BATCH} total=${TOTAL} balanced_labels=${BALANCED_LABELS}"
echo "  global_batch_range=[${BATCH_START},${BATCH_END:-auto}) shard=${SHARD_ID:-none}/${NUM_SHARDS:-none}"
echo "  lr=${LR} bn_patience=${BN_PATIENCE} stage_transition_noise=${STAGE_TRANSITION_NOISE}"
echo "  shape=${L_SHAPE} patch=${PATCH} cam=${L_CAM}/H[${E_CAM_MIN},${E_CAM}] cam_compact=${L_CAM_COMPACT} tv=${L_TV}"
echo "  edge=${L_EDGE} mode=${EDGE_MODE} dir/iso/ms=${EDGE_DIRECTION_W}/${EDGE_ISOLATION_W}/${EDGE_MULTISCALE_W} legacy_entropy_target=${E_EDGE}"
echo "  soft_cam_edge=${SOFT_CAM_EDGE} threshold/temp/dilate/ema=${SOFT_CAM_THRESHOLD}/${SOFT_CAM_TEMPERATURE}/${SOFT_CAM_DILATION}/${SOFT_CAM_EMA}"
echo "  edge_bg_weight=${EDGE_BG_WEIGHT} max_ratio=${EDGE_BG_MAX_RATIO} (0=metric-only)"
echo "  shape_min_stage=${SHAPE_MIN_STAGE} warmup=${SHAPE_WARMUP_ITERS} ramp=${SHAPE_RAMP_ITERS}"
if [[ "${SHAPE_LOSS_MODE}" == "composition_margin" ]]; then
    echo "  shape_loss=${SHAPE_LOSS_MODE} part_gap=${SHAPE_PART_GAP} broken_gap=${SHAPE_BROKEN_GAP} start_conf=${SHAPE_START_CONF} ramp_once=${SHAPE_RAMP_ONCE}"
else
    echo "  shape_loss=${SHAPE_LOSS_MODE} margin=${SHAPE_MARGIN} start_conf=${SHAPE_START_CONF} ramp_once=${SHAPE_RAMP_ONCE}"
fi
echo "  shape_cam_foreground=mass${SHAPE_CAM_MASS} patches=[${SHAPE_CAM_MIN_PATCHES},${SHAPE_CAM_MAX_PATCHES}]"
echo "  shape_lowpass_size=${SHAPE_LOWPASS_SIZE}"
echo "  shape_lowpass_sizes=${SHAPE_LOWPASS_SIZES}"
echo "  shape_controlled=grid${SHAPE_GRID_SIZE} pos_margin=${SHAPE_MARGIN} neg_margin=${SHAPE_NEGATIVE_MARGIN}"
echo "  shape_composition=grid${SHAPE_GRID_SIZE} part_gap=${SHAPE_PART_GAP} broken_gap=${SHAPE_BROKEN_GAP}"
echo "  bilateral=kernel${SHAPE_BILATERAL_KERNEL} sigma_color/space=${SHAPE_BILATERAL_SIGMA_COLOR}/${SHAPE_BILATERAL_SIGMA_SPACE}"
echo "  crop_consistency=${L_CROP_CONSISTENCY} min_stage=${CROP_CONSISTENCY_MIN_STAGE} warmup/ramp=${CROP_CONSISTENCY_WARMUP_ITERS}/${CROP_CONSISTENCY_RAMP_ITERS} every=${CROP_CONSISTENCY_EVERY}"
echo "  crop_consistency_view=scale[${CROP_CONSISTENCY_SCALE_MIN},${CROP_CONSISTENCY_SCALE_MAX}] temp=${CROP_CONSISTENCY_TEMPERATURE} start_conf=${CROP_CONSISTENCY_START_CONF}"
echo "  cam_entropy_min_stage=${CAM_ENTROPY_MIN_STAGE} warmup=${CAM_ENTROPY_WARMUP_ITERS} ramp=${CAM_ENTROPY_RAMP_ITERS}"
echo "  cam_area=${L_CAM_AREA}/A[${CAM_AREA_MIN},${CAM_AREA_MAX}] threshold=${CAM_AREA_THRESHOLD} temperature=${CAM_AREA_TEMPERATURE}"
echo "  cam_area_min_stage=${CAM_AREA_MIN_STAGE} warmup=${CAM_AREA_WARMUP_ITERS} weight_ramp=${CAM_AREA_RAMP_ITERS} ramp_once=1"
echo "  cam_area_target=[${CAM_AREA_START_MIN},${CAM_AREA_START_MAX}]->[${CAM_AREA_MIN},${CAM_AREA_MAX}] target_ramp=${CAM_AREA_TARGET_RAMP_ITERS}"
echo "  cam_phase_auto_stop=${CAM_PHASE_AUTO_STOP} stop_min_stage=${CAM_PHASE_STOP_MIN_STAGE} window=${CAM_PHASE_STABILITY_WINDOW}"
echo "  cam_phase_conditions=area_loss<=${CAM_PHASE_AREA_LOSS_THRESHOLD} in_band>=${CAM_PHASE_IN_BAND_RATIO} onehot<=${CAM_PHASE_ONEHOT_THRESHOLD} lcc>=${CAM_PHASE_LCC_RATIO}"
echo "  stage3_peak_metrics=${STAGE3_PEAK_METRICS} every=${STAGE3_PEAK_EVERY} threshold=${STAGE3_PEAK_THRESHOLD} min_distance=${STAGE3_PEAK_MIN_DISTANCE} (metric-only)"
echo "  stage3_residual_metrics=${STAGE3_RESIDUAL_METRICS} cam_threshold=${STAGE3_RESIDUAL_CAM_THRESHOLD} dilation=${STAGE3_RESIDUAL_DILATION} feather=${STAGE3_RESIDUAL_MASK_FEATHER} (metric-only)"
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

CAM_PHASE_ARGS=()
if [[ "${CAM_PHASE_AUTO_STOP}" == "1" ]]; then
    CAM_PHASE_ARGS+=(--cam_phase_auto_stop)
fi

STAGE3_PEAK_ARGS=()
if [[ "${STAGE3_PEAK_METRICS}" == "1" ]]; then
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

TEACHER_ARGS=()
if [[ -n "${TEACHER_CHECKPOINT}" ]]; then
    TEACHER_ARGS+=(--teacher_checkpoint "${TEACHER_CHECKPOINT}")
fi

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u shapeq_adaptive_erase.py \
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
echo "  - 기존 mode: shape_foreground/shape_shuffle/shape_lowpass_iter*.png 확인"
if [[ "${STRUCTURAL_PRESET}" == "5" ]]; then
    echo "  - composition view: cam/shape_part_iter*.png, shape_broken_iter*.png"
    echo "  - composition metric: whole/part/broken, part_gap/broken_gap, joint_sat"
fi
echo "  - cam/softcam_union_iter*.png와 로그 softA/bgR/bgL로 soft CAM 확인"
if [[ "${STAGE3_PEAK_METRICS}" == "1" ]]; then
    echo "  - cam/stage3_gradcamheat_iter*.png, stage3_peakoverlay_iter*.png"
    echo "  - loss history의 stage3_peak_* 열 (metric-only)"
fi
if [[ "${STAGE3_RESIDUAL_METRICS}" == "1" ]]; then
    echo "  - cam/stage3_mainregion_mask/erased 및 stage3_residual_camoverlay_iter*.png"
    echo "  - loss history의 stage3_residual_* 열과 stage3_residual_history_batch*.tsv"
fi
echo "  - loss history의 erase_rounds_* 컬럼 확인"
