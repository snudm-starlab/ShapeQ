#!/usr/bin/env bash
# Calibrate composition views on saved synthetic images with forward passes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}"
while [[ "${SRC_DIR}" != "/" && ! -f "${SRC_DIR}/diagnose_composition_views.py" ]]; do
    SRC_DIR="$(dirname "${SRC_DIR}")"
done
if [[ ! -f "${SRC_DIR}/diagnose_composition_views.py" ]]; then
    echo "Cannot find diagnose_composition_views.py." >&2
    exit 2
fi
MODEL="${MODEL:-resnet18}"
TARGET_CLASS="${TARGET_CLASS:-7}"
GPU="${GPU:-0}"
MAX_IMAGES="${MAX_IMAGES:-16}"
GRID_COUNT="${GRID_COUNT:-16}"
COMPOSITION_GRID="${COMPOSITION_GRID:-6}"
PART_BLOCKS="${PART_BLOCKS:-1,2,3,4}"
BROKEN_BLOCKS="${BROKEN_BLOCKS:-2,3,4,6}"
BROKEN_TRIALS="${BROKEN_TRIALS:-4}"
REQUIRED_GAP="${REQUIRED_GAP:-1.0}"
SEED="${SEED:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
INPUT_DIR="${INPUT_DIR:-}"
GRID_IMAGE="${GRID_IMAGE:-}"

if [[ -n "${INPUT_DIR}" && -n "${GRID_IMAGE}" ]]; then
    echo "Specify only one of INPUT_DIR and GRID_IMAGE." >&2
    exit 2
fi
if [[ -z "${INPUT_DIR}" && -z "${GRID_IMAGE}" ]]; then
    echo "Set INPUT_DIR=<run/final> or GRID_IMAGE=<final_grid.png>." >&2
    exit 2
fi

if [[ -n "${INPUT_DIR}" ]]; then
    INPUT_ARGS=(--input_dir "${INPUT_DIR}")
    DEFAULT_OUT="${INPUT_DIR}/composition_diagnostic"
else
    INPUT_ARGS=(--grid_image "${GRID_IMAGE}" --grid_count "${GRID_COUNT}")
    GRID_PARENT="$(cd "$(dirname "${GRID_IMAGE}")" && pwd)"
    DEFAULT_OUT="${GRID_PARENT}/composition_diagnostic"
fi
OUT="${OUT:-${DEFAULT_OUT}}"

echo "=============================================================="
echo "  Composition view forward-only diagnostic"
echo "  model=${MODEL} target_class=${TARGET_CLASS} max_images=${MAX_IMAGES}"
echo "  grid=${COMPOSITION_GRID} part_blocks=${PART_BLOCKS}"
echo "  broken_blocks=${BROKEN_BLOCKS} trials=${BROKEN_TRIALS}"
echo "  required_gap=${REQUIRED_GAP} seed=${SEED}"
echo "  input_dir=${INPUT_DIR:-none} grid_image=${GRID_IMAGE:-none}"
echo "  output=${OUT}"
echo "=============================================================="

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u "${SRC_DIR}/diagnose_composition_views.py" \
    "${INPUT_ARGS[@]}" \
    --model_name "${MODEL}" \
    --target_class "${TARGET_CLASS}" \
    --max_images "${MAX_IMAGES}" \
    --composition_grid "${COMPOSITION_GRID}" \
    --part_blocks "${PART_BLOCKS}" \
    --broken_blocks "${BROKEN_BLOCKS}" \
    --broken_trials "${BROKEN_TRIALS}" \
    --required_gap "${REQUIRED_GAP}" \
    --seed "${SEED}" \
    --output_dir "${OUT}"

echo ""
echo "Output files:"
echo "  ${OUT}/summary.tsv"
echo "  ${OUT}/part_metrics.tsv"
echo "  ${OUT}/broken_metrics.tsv"
echo "  ${OUT}/part_{masked,crop}_block*.png"
echo "  ${OUT}/broken_{shuffle,rotation}_block*.png"
