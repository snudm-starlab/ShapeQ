#!/usr/bin/env bash
# Phase 0 fine-tune: load synthetic-pickle shards produced by run_cifar100_gen_baseline.sh
# and run main_direct.py once. Records best Top1.
#
# Defaults come from devops/config.env. Just run:
#     bash devops/run_cifar100_finetune.sh
# By default it picks the most recent devops/runs/gen_*/ directory.
# Override with GEN_RUN_DIR=... to point at a specific generation run.
#
# main_direct.py auto-discovers shards via a "<prefix>_data_shard{N}.pickle" pattern
# (see ShapeQ/src/main_direct.py:226-270). The base config/cifar100_4bit.hocon stays
# untouched; a per-run substituted copy is written under the run output dir.
#
# Outputs (under devops/runs/ft_<model>_<ts>/):
#   conf.hocon              - hocon with placeholders substituted
#   finetune.console.log    - full stdout
#   best_top1.txt           - parsed best Top1 (or NA)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${SCRIPT_DIR}/config.env" ]]; then
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/config.env"
fi

if [[ -z "${GEN_RUN_DIR:-}" ]]; then
  GEN_RUN_DIR="$(ls -dt "${SCRIPT_DIR}/runs/"gen_*/ 2>/dev/null | head -n 1 || true)"
  GEN_RUN_DIR="${GEN_RUN_DIR%/}"
fi
if [[ -z "${GEN_RUN_DIR:-}" || ! -d "${GEN_RUN_DIR}" ]]; then
  echo "No generation run found under ${SCRIPT_DIR}/runs/gen_*." >&2
  echo "Run devops/run_cifar100_gen_baseline.sh first, or set GEN_RUN_DIR=..." >&2
  exit 1
fi
echo "[ft] using GEN_RUN_DIR=${GEN_RUN_DIR}"

if [[ -z "${DATA_PATH:-}" || "${DATA_PATH}" == /path/to/* ]]; then
  echo "DATA_PATH is not set to a real path (current: '${DATA_PATH:-}')." >&2
  echo "Edit ${SCRIPT_DIR}/config.env and set DATA_PATH to the CIFAR-100 directory." >&2
  exit 1
fi

if [[ -f "${GEN_RUN_DIR}/run_meta.env" ]]; then
  # shellcheck disable=SC1091
  source "${GEN_RUN_DIR}/run_meta.env"
fi

MODEL="${MODEL:?MODEL not set (and not in ${GEN_RUN_DIR}/run_meta.env)}"
PICKLE_DIR="${PICKLE_DIR:?PICKLE_DIR not set in ${GEN_RUN_DIR}/run_meta.env}"
PICKLE_PREFIX="${PICKLE_PREFIX:?PICKLE_PREFIX not set in ${GEN_RUN_DIR}/run_meta.env}"

GPU_ID="${GPU_ID:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
CONF_BASE="${CONF_BASE:-${SRC_ROOT}/config/cifar100_4bit.hocon}"

LAMBDA_CE="${LAMBDA_CE:-1.0}"
LAMBDA_CAM="${LAMBDA_CAM:-8}"
LAMBDA_PERT="${LAMBDA_PERT:-0.3}"
D_ZERO="${D_ZERO:-8}"
TAU_SELCE="${TAU_SELCE:-0.5}"

TEMPERATURE="${TEMPERATURE:-20}"
ALPHA="${ALPHA:-20}"
LR_S="${LR_S:-0.0001}"
EPOCHS="${EPOCHS:-}"   # empty = leave hocon's nEpochs untouched

RUN_TS_FT="${RUN_TS_FT:-$(date +%m_%d_%H_%M_%S)}"
FT_OUT="${SCRIPT_DIR}/runs/ft_${MODEL}_${RUN_TS_FT}"
mkdir -p "${FT_OUT}"

GEN_DATA_PREFIX="${PICKLE_DIR}/${PICKLE_PREFIX}_data_shard"
GEN_LABEL_PREFIX="${PICKLE_DIR}/${PICKLE_PREFIX}_label_shard"

shopt -s nullglob
gen_pickles=( "${GEN_DATA_PREFIX}"*.pickle )
shopt -u nullglob
if [[ ${#gen_pickles[@]} -eq 0 ]]; then
  echo "No pickles match: ${GEN_DATA_PREFIX}*.pickle" >&2
  echo "Re-run gen baseline, or check PICKLE_DIR/PICKLE_PREFIX in ${GEN_RUN_DIR}/run_meta.env" >&2
  exit 1
fi
echo "[ft] found ${#gen_pickles[@]} synthetic-data pickle shard(s)"

CONF_OUT="${FT_OUT}/conf.hocon"
sed_args=(
  -e "s|^model_name = .*|model_name = ${MODEL}|"
  -e "s|^generateDataPath = .*|generateDataPath = \"${GEN_DATA_PREFIX}\"|"
  -e "s|^generateLabelPath = .*|generateLabelPath = \"${GEN_LABEL_PREFIX}\"|"
  -e "s|^dataPath = .*|dataPath = \"${DATA_PATH}\"|"
  -e "s|^temperature = .*|temperature = ${TEMPERATURE}|"
  -e "s|^alpha = .*|alpha = ${ALPHA}|"
  -e "s|^lr_S = .*|lr_S = ${LR_S}|"
)
if [[ -n "${EPOCHS}" ]]; then
  sed_args+=( -e "s|^nEpochs = .*|nEpochs = ${EPOCHS}|" )
fi
sed "${sed_args[@]}" "${CONF_BASE}" > "${CONF_OUT}"

echo "[ft] model=${MODEL}  conf=${CONF_OUT}"
echo "[ft] data_path=${DATA_PATH}"
echo "[ft] gen_run=${GEN_RUN_DIR}"
echo "[ft] out=${FT_OUT}"

console_log="${FT_OUT}/finetune.console.log"
cd "${SRC_ROOT}"

set +e
CUDA_VISIBLE_DEVICES="${GPU_ID}" torchrun --nproc_per_node "${NPROC_PER_NODE}" main_direct.py \
  --conf_path "${CONF_OUT}" \
  --lambda_ce "${LAMBDA_CE}" \
  --lambda_cam "${LAMBDA_CAM}" \
  --lambda_pert "${LAMBDA_PERT}" \
  --d_zero "${D_ZERO}" \
  --tau_selce "${TAU_SELCE}" \
  2>&1 | tee "${console_log}"
status_code=${PIPESTATUS[0]}
set -e

best_top1="$(grep -Eo 'Top1 Accuracy: [0-9]+(\.[0-9]+)?' "${console_log}" | awk '{print $3}' | tail -n 1 || true)"
[[ -z "${best_top1}" ]] && best_top1="NA"
echo "${best_top1}" > "${FT_OUT}/best_top1.txt"

echo
echo "[ft] status=${status_code}  best_top1=${best_top1}"
echo "[ft] log:   ${console_log}"
echo "[ft] top1:  ${FT_OUT}/best_top1.txt"
