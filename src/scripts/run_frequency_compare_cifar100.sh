#!/usr/bin/env bash
set -euo pipefail

# Frequency comparison for synthetic data generation (ImageNet, ResNet50)
# Conditions:
#   1) CE-only  : beta>0, bns_weight_scale=0
#   2) BN-only  : beta=0, bns_weight_scale>0
#   3) CE+BN    : beta>0, bns_weight_scale>0
#
# Run this script from repository root or from SynQ_/src.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODEL="resnet50"
# ResNet50 + 224x224는 메모리 사용량이 커서 64~128 권장
BATCH=128
# 짧은 실험용
NUM_DATA=2048
NUM_ITERS=1000
GROUP=1
LR=0.5
TEST_BATCH=256

# run_generate_imagenet.sh 기본 설정 참고
GAMMA=0.5

# 비교 실험의 안정성을 위해 보조 loss는 끄고 CE/BN 축만 비교
L_SHAPE=0.0
L_TV_COARSE=0.0
L_TV_FINE=0.0

OUT_ROOT="./freq_compare_runs/imagenet_resnet50_$(date +%m%d_%H%M%S)"
mkdir -p "${OUT_ROOT}"

run_case () {
  local NAME="$1"
  local BETA="$2"
  local BNS_SCALE="$3"

  local SAVE_HEAD="${OUT_ROOT}/${NAME}"
  mkdir -p "${SAVE_HEAD}"

  echo "============================================================"
  echo "[RUN] ${NAME}"
  echo "  beta=${BETA}, bns_weight_scale=${BNS_SCALE}"
  echo "  save_path_head=${SAVE_HEAD}"
  echo "============================================================"

  python data_generate/generate_data.py \
    --model "${MODEL}" \
    --batch_size "${BATCH}" \
    --test_batch_size "${TEST_BATCH}" \
    --num_data "${NUM_DATA}" \
    --group "${GROUP}" \
    --beta "${BETA}" \
    --gamma "${GAMMA}" \
    --bns_weight_scale "${BNS_SCALE}" \
    --lambda_shape "${L_SHAPE}" \
    --lambda_tv_coarse "${L_TV_COARSE}" \
    --lambda_tv_fine "${L_TV_FINE}" \
    --num_iters "${NUM_ITERS}" \
    --lr "${LR}" \
    --save_interval 100 \
    --print_freq 50 \
    --save_path_head "${SAVE_HEAD}"
}

run_case "ce_only" "0.1" "0.0"
run_case "bn_only" "0.0" "0.1"
run_case "ce_plus_bn" "0.1" "0.1"

echo
echo "Done. Frequency curves and CSV files are under:"
echo "  ${OUT_ROOT}/*/frequency_analysis/"
