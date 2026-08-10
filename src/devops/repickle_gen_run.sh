#!/usr/bin/env bash
# Re-run pickle conversion (and optional loss parsing) on an existing gen run
# whose PNG images are already produced under <OUTPUT_ROOT>/gen_output/final/,
# but whose downstream steps (PNG symlink + make_synq_pickle + parse_gen_log)
# didn't complete — e.g. when run_imagenet_gen_baseline.sh died after the python
# generator finished but before pickle conversion.
#
# Usage:
#     bash devops/repickle_gen_run.sh <OUTPUT_ROOT>
# Example:
#     bash devops/repickle_gen_run.sh \
#       /root/kadap/MyDisk/tools/ide/ShapeQ/src/DevOps/runs/gen_imagenet_resnet18_ts_lbn20_06_02_11_50_05
#
# Optional env overrides:
#     DATASET=imagenet|cifar100|cifar10        (default: imagenet)
#     IMG_SIZE=224|32                          (default by dataset)
#     PICKLE_PREFIX=<custom>                   (default: extracted from dir name)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <OUTPUT_ROOT>" >&2
  echo "  OUTPUT_ROOT: gen run dir containing gen_output/final/synthetic_class*_img*.png" >&2
  exit 1
fi

OUTPUT_ROOT="${1%/}"   # strip trailing slash
if [[ ! -d "${OUTPUT_ROOT}" ]]; then
  echo "[repickle] ERROR: OUTPUT_ROOT not found: ${OUTPUT_ROOT}" >&2
  exit 1
fi

TWOSTAGE_OUT="${OUTPUT_ROOT}/gen_output"
CLEAN_DIR="${OUTPUT_ROOT}/clean_images"
PICKLE_OUT="${OUTPUT_ROOT}/synq_pickles"

DATASET="${DATASET:-imagenet}"
case "${DATASET}" in
  cifar10|cifar100) IMG_SIZE="${IMG_SIZE:-32}" ;;
  imagenet)         IMG_SIZE="${IMG_SIZE:-224}" ;;
  *)                IMG_SIZE="${IMG_SIZE:-0}" ;;
esac

# Extract <model>_<TAG> from dir name and default PICKLE_PREFIX.
#   Expected dir name: gen_<dataset>_<model>_<TAG>_<MM_DD_HH_MM_SS>
#   PICKLE_PREFIX     : shapeq_<dataset>_<model>_<TAG>
if [[ -z "${PICKLE_PREFIX:-}" ]]; then
  base="$(basename "${OUTPUT_ROOT}")"
  trimmed="${base#gen_${DATASET}_}"
  tag="$(echo "${trimmed}" | sed -E 's/_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}$//')"
  PICKLE_PREFIX="shapeq_${DATASET}_${tag}"
fi

echo "[repickle] OUTPUT_ROOT   = ${OUTPUT_ROOT}"
echo "[repickle] DATASET       = ${DATASET}"
echo "[repickle] IMG_SIZE      = ${IMG_SIZE}"
echo "[repickle] PICKLE_PREFIX = ${PICKLE_PREFIX}"

# 0) sanity check: PNGs exist
shopt -s nullglob
pngs=( "${TWOSTAGE_OUT}/final/"synthetic_class*_img*.png )
shopt -u nullglob
if [[ ${#pngs[@]} -eq 0 ]]; then
  echo "[repickle] ERROR: no synthetic_class*_img*.png under ${TWOSTAGE_OUT}/final/" >&2
  exit 1
fi
echo "[repickle] found ${#pngs[@]} per-image PNG(s)"

mkdir -p "${CLEAN_DIR}" "${PICKLE_OUT}"

# 1) PNG -> CLEAN_DIR symlink (skipped: symlinks already in place)
# linked=0
# shopt -s nullglob
# for f in "${TWOSTAGE_OUT}/final/"synthetic_class*_img*.png; do
#   ln -sf "${f}" "${CLEAN_DIR}/$(basename "${f}")"
#   linked=$((linked + 1))
# done
# shopt -u nullglob
# echo "[repickle] staged ${linked} PNG symlinks under ${CLEAN_DIR}"
echo "[repickle] reusing existing symlinks: $(ls "${CLEAN_DIR}" 2>/dev/null | wc -l) file(s) under ${CLEAN_DIR}"

# 2) PNG -> SynQ pickle
echo "[repickle] converting PNG -> SynQ pickles"
python "${SRC_ROOT}/scripts/make_synq_pickle.py" \
  --image_root "${CLEAN_DIR}" \
  --output_dir "${PICKLE_OUT}" \
  --prefix "${PICKLE_PREFIX}" \
  --dataset "${DATASET}" \
  --shards 4 \
  --size "${IMG_SIZE}" \
  2>&1 | tee "${OUTPUT_ROOT}/make_pickle.console.log"

# 3) parse loss history (skip if already exists)
if [[ ! -f "${OUTPUT_ROOT}/gen_metrics.csv" ]]; then
  echo "[repickle] parsing loss_history TSV -> gen_metrics.csv / gen_summary.csv"
  python "${SCRIPT_DIR}/parse_gen_log.py" \
    --log_dir "${TWOSTAGE_OUT}" \
    --output_csv "${OUTPUT_ROOT}/gen_metrics.csv" \
    --output_summary "${OUTPUT_ROOT}/gen_summary.csv" \
    || echo "[repickle] (parse_gen_log failed — pickle 변환은 정상 종료)"
fi

# 4) run_meta.env (skip if already exists)
if [[ ! -f "${OUTPUT_ROOT}/run_meta.env" ]]; then
  cat > "${OUTPUT_ROOT}/run_meta.env" <<EOF
DATASET=${DATASET}
PICKLE_DIR=${PICKLE_OUT}
PICKLE_PREFIX=${PICKLE_PREFIX}
EOF
fi

echo
echo "[repickle] done."
echo "[repickle] pickles: ${PICKLE_OUT}/${PICKLE_PREFIX}_{data,label}_shard{1..4}.pickle"
echo
echo "Next (IntraQ ft):"
echo "  cd ../../IntraQ"
echo "  PICKLE_DATA_PREFIX=${PICKLE_OUT}/${PICKLE_PREFIX}_data_shard \\"
echo "  PICKLE_LABEL_PREFIX=${PICKLE_OUT}/${PICKLE_PREFIX}_label_shard \\"
echo "  bash devops/run_imagenet_intraq_finetune.sh"
