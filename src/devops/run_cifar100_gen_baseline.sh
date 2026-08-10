#!/usr/bin/env bash
# Phase 0 baseline: ShapeQ two-stage synthetic generation + SynQ-pickle conversion + log parsing.
#
# Wraps:
#   - generate_synthetic_images_twostage.py   (image generation)
#   - scripts/make_synq_pickle.py             (PNG -> SynQ-compatible pickles)
#   - devops/parse_gen_log.py                 (loss_history_batch*.txt -> CSV)
#
# Defaults come from devops/config.env. Just run:
#     bash devops/run_cifar100_gen_baseline.sh
# Override any default inline:  RUN_TAG=lr10 LR=0.10 bash devops/run_cifar100_gen_baseline.sh
#
# Output layout (devops/runs/gen_<model>_<tag>_<ts>/):
#   twostage_output/                generator outputs (PNGs, .pt, loss_history TSV)
#   twostage_output/final/          final synthetic images + checkpoints
#   clean_images/                   symlinks to synthetic_class*.png only (for make_synq_pickle)
#   synq_pickles/                   <prefix>_data_shard{1..4}.pickle / *_label_shard{1..4}.pickle
#   gen_metrics.csv                 per-iter (batch,stage,resolution,it,total,onehot,bn,tv,cam,...)
#   gen_summary.csv                 per-stage plateau summary (tail-window mean of each loss)
#   twostage.console.log            full generator stdout
#   make_pickle.console.log         pickle-conversion stdout
#   run_meta.env                    paths + identity for the matching finetune step

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${SCRIPT_DIR}/config.env" ]]; then
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/config.env"
fi

MODEL="${MODEL:-resnet20_cifar100}"
DATASET="${DATASET:-cifar100}"
RUN_TAG="${RUN_TAG:-baseline}"
RUN_TS="${RUN_TS:-$(date +%m_%d_%H_%M_%S)}"

BATCH_SIZE="${BATCH_SIZE:-256}"
TOTAL_IMAGES="${TOTAL_IMAGES:-256}"
LR="${LR:-0.05}"
L_ONEHOT="${L_ONEHOT:-0.5}"
L_BN="${L_BN:-1.0}"
L_TV="${L_TV:-0.5}"
L_L2="${L_L2:-0.05}"
L_EDGE="${L_EDGE:-0.1}"
L_ERASE="${L_ERASE:-0.05}"
L_SHAPE="${L_SHAPE:-0.3}"
E_CAM="${E_CAM:-3.2}"
E_EDGE="${E_EDGE:-6.0}"
R_ERASE="${R_ERASE:-0.3}"
COARSE_RES="${COARSE_RES:-16}"
COARSE_ITERS="${COARSE_ITERS:-2000}"
FINE_ITERS="${FINE_ITERS:-2500}"
TRANSITION_NOISE="${TRANSITION_NOISE:-0.02}"
USE_CAM_ERASING="${USE_CAM_ERASING:-true}"
USE_SHAPE_SHUFFLE="${USE_SHAPE_SHUFFLE:-true}"

# Multi-stage opt-in: set both to enable N-stage generator (overrides COARSE_*/FINE_ITERS)
STAGES_RES="${STAGES_RES:-}"
STAGES_ITERS="${STAGES_ITERS:-}"

GPU_ID="${GPU_ID:-0}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/runs/gen_${MODEL}_${RUN_TAG}_${RUN_TS}}"
TWOSTAGE_OUT="${OUTPUT_ROOT}/twostage_output"
CLEAN_DIR="${OUTPUT_ROOT}/clean_images"
PICKLE_OUT="${OUTPUT_ROOT}/synq_pickles"
PICKLE_PREFIX="shapeq_${MODEL}_${RUN_TAG}"

mkdir -p "${OUTPUT_ROOT}" "${PICKLE_OUT}"

echo "[gen] model=${MODEL}  dataset=${DATASET}  tag=${RUN_TAG}  ts=${RUN_TS}"
echo "[gen] coarse=${COARSE_RES}x ${COARSE_ITERS}it  fine=img_size ${FINE_ITERS}it  lr=${LR}"
echo "[gen] L_onehot=${L_ONEHOT} L_bn=${L_BN} L_tv=${L_TV} L_l2=${L_L2} L_edge=${L_EDGE} L_shape=${L_SHAPE} L_erase=${L_ERASE}"
echo "[gen] output_root=${OUTPUT_ROOT}"

extra_flags=()
case "${USE_CAM_ERASING,,}" in true|1|yes) extra_flags+=(--use_cam_erasing) ;; esac
case "${USE_SHAPE_SHUFFLE,,}" in true|1|yes) extra_flags+=(--use_shape_shuffle) ;; esac

case "${DATASET}" in
  cifar10|cifar100) IMG_SIZE=32 ;;
  imagenet)         IMG_SIZE=224 ;;
  *)                IMG_SIZE=0 ;;
esac

cd "${SRC_ROOT}"

console_log="${OUTPUT_ROOT}/twostage.console.log"
echo "[gen] running generator -> ${console_log}"

gen_args=(
  --model_name "${MODEL}"
  --dataset "${DATASET}"
  --batch_size "${BATCH_SIZE}"
  --total_images "${TOTAL_IMAGES}"
  --lr "${LR}"
  --output_dir "${TWOSTAGE_OUT}"
  --lambda_onehot "${L_ONEHOT}"
  --lambda_bn "${L_BN}"
  --lambda_tv "${L_TV}"
  --lambda_l2 "${L_L2}"
  --lambda_edge "${L_EDGE}"
  --lambda_shape "${L_SHAPE}"
  --cam_target_entropy "${E_CAM}"
  --edge_target_entropy "${E_EDGE}"
  --lambda_adv_erase "${L_ERASE}"
  --cam_erase_ratio "${R_ERASE}"
  --stage_transition_noise "${TRANSITION_NOISE}"
)

if [[ -n "${STAGES_RES}" ]]; then
  if [[ -z "${STAGES_ITERS}" ]]; then
    echo "[gen] ERROR: STAGES_RES set but STAGES_ITERS missing" >&2
    exit 1
  fi
  gen_script="generate_synthetic_images_multistage.py"
  gen_args+=( --resolutions "${STAGES_RES}" --iters_per_stage "${STAGES_ITERS}" )
  echo "[gen] mode=multi-stage  resolutions=${STAGES_RES}  iters=${STAGES_ITERS}"
else
  gen_script="generate_synthetic_images_twostage.py"
  gen_args+=(
    --coarse_resolution "${COARSE_RES}"
    --coarse_iters "${COARSE_ITERS}"
    --fine_iters "${FINE_ITERS}"
  )
  echo "[gen] mode=two-stage  coarse=${COARSE_RES}x ${COARSE_ITERS}it  fine_iters=${FINE_ITERS}"
fi

gen_args+=( "${extra_flags[@]}" )

CUDA_VISIBLE_DEVICES="${GPU_ID}" python -u "${gen_script}" "${gen_args[@]}" \
  2>&1 | tee "${console_log}"

# make_synq_pickle.py errors on filenames without "class<digits>". The generator's
# final/ also contains final_grid_batch*.png and latent_checkpoint_batch*.pt, so we
# stage symlinks of the per-image PNGs into a clean directory before conversion.
mkdir -p "${CLEAN_DIR}"
shopt -s nullglob
linked=0
for f in "${TWOSTAGE_OUT}/final/"synthetic_class*_img*.png; do
  ln -sf "${f}" "${CLEAN_DIR}/$(basename "${f}")"
  linked=$((linked + 1))
done
shopt -u nullglob
echo "[gen] staged ${linked} per-class PNG symlinks under ${CLEAN_DIR}"
if [[ ${linked} -eq 0 ]]; then
  echo "[gen] no synthetic_class*_img*.png produced under ${TWOSTAGE_OUT}/final/" >&2
  exit 1
fi

echo "[gen] converting PNG -> SynQ pickles"
python "${SRC_ROOT}/scripts/make_synq_pickle.py" \
  --image_root "${CLEAN_DIR}" \
  --output_dir "${PICKLE_OUT}" \
  --prefix "${PICKLE_PREFIX}" \
  --dataset "${DATASET}" \
  --shards 4 \
  --size "${IMG_SIZE}" \
  2>&1 | tee "${OUTPUT_ROOT}/make_pickle.console.log"

echo "[gen] parsing loss_history TSV -> gen_metrics.csv / gen_summary.csv"
python "${SCRIPT_DIR}/parse_gen_log.py" \
  --log_dir "${TWOSTAGE_OUT}" \
  --output_csv "${OUTPUT_ROOT}/gen_metrics.csv" \
  --output_summary "${OUTPUT_ROOT}/gen_summary.csv"

cat > "${OUTPUT_ROOT}/run_meta.env" <<EOF
MODEL=${MODEL}
DATASET=${DATASET}
RUN_TAG=${RUN_TAG}
RUN_TS=${RUN_TS}
PICKLE_DIR=${PICKLE_OUT}
PICKLE_PREFIX=${PICKLE_PREFIX}
TOTAL_IMAGES=${TOTAL_IMAGES}
COARSE_ITERS=${COARSE_ITERS}
FINE_ITERS=${FINE_ITERS}
EOF

echo
echo "[gen] done."
echo "[gen] images:  ${TWOSTAGE_OUT}/final/"
echo "[gen] pickles: ${PICKLE_OUT}/${PICKLE_PREFIX}_{data,label}_shard{1..4}.pickle"
echo "[gen] metrics: ${OUTPUT_ROOT}/gen_metrics.csv"
echo "[gen] summary: ${OUTPUT_ROOT}/gen_summary.csv"
echo "[gen] meta:    ${OUTPUT_ROOT}/run_meta.env"
echo
echo "Next:  bash ${SCRIPT_DIR}/run_cifar100_finetune.sh"
