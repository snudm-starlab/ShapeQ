#!/usr/bin/env bash
# Phase 1 fine-tune sweep: same GEN_RUN_DIR, vary fine-tune hyperparameters.
#
# Reads devops/cifar100_ft_grid.tsv row by row and invokes
# devops/run_cifar100_finetune.sh once per row, holding GEN_RUN_DIR fixed.
# Results land in devops/runs/ftsweep_<gen_dir>_<ts>/results.csv and a
# leaderboard is printed at the end.
#
# Defaults come from devops/config.env. Just run:
#     bash devops/run_cifar100_ft_sweep.sh
# By default it uses the most recent devops/runs/gen_*/ as GEN_RUN_DIR.
# Override:
#     GEN_RUN_DIR=devops/runs/gen_resnet20_cifar100_baseline_<ts> \
#       bash devops/run_cifar100_ft_sweep.sh
# Or pick a specific grid file:
#     GRID_FILE=devops/cifar100_ft_grid.tsv bash devops/run_cifar100_ft_sweep.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${SCRIPT_DIR}/config.env" ]]; then
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/config.env"
fi

GRID_FILE="${GRID_FILE:-${SCRIPT_DIR}/cifar100_ft_grid.tsv}"

if [[ -z "${GEN_RUN_DIR:-}" ]]; then
  GEN_RUN_DIR="$(ls -dt "${SCRIPT_DIR}/runs/"gen_*/ 2>/dev/null | head -n 1 || true)"
  GEN_RUN_DIR="${GEN_RUN_DIR%/}"
fi
if [[ -z "${GEN_RUN_DIR:-}" || ! -d "${GEN_RUN_DIR}" ]]; then
  echo "No GEN_RUN_DIR set or auto-detectable under ${SCRIPT_DIR}/runs/gen_*." >&2
  echo "Run devops/run_cifar100_gen_baseline.sh first, or set GEN_RUN_DIR=..." >&2
  exit 1
fi

if [[ -z "${DATA_PATH:-}" || "${DATA_PATH}" == /path/to/* ]]; then
  echo "DATA_PATH is not set to a real path. Edit ${SCRIPT_DIR}/config.env." >&2
  exit 1
fi

if [[ ! -f "${GRID_FILE}" ]]; then
  echo "Grid file not found: ${GRID_FILE}" >&2
  exit 1
fi

SWEEP_TS="${SWEEP_TS:-$(date +%m_%d_%H_%M_%S)}"
GEN_TAG="$(basename "${GEN_RUN_DIR}")"
SWEEP_OUT="${SCRIPT_DIR}/runs/ftsweep_${GEN_TAG}_${SWEEP_TS}"
mkdir -p "${SWEEP_OUT}"

RESULTS_CSV="${SWEEP_OUT}/results.csv"
echo "row_idx,run_name,start_kst,status,lambda_ce,lambda_cam,lambda_pert,d_zero,tau_selce,temperature,alpha,lr_s,best_top1,ft_dir" \
  > "${RESULTS_CSV}"

echo "[sweep] gen_run_dir = ${GEN_RUN_DIR}"
echo "[sweep] grid_file   = ${GRID_FILE}"
echo "[sweep] sweep_out   = ${SWEEP_OUT}"

row_idx=0
while IFS=$'\t' read -r run_name lambda_ce lambda_cam lambda_pert d_zero tau_selce temperature alpha lr_s _rest; do
  if [[ -z "${run_name// }" || "${run_name:0:1}" == "#" ]]; then
    continue
  fi
  # Fall back to env / config.env defaults if extra KD columns are absent
  : "${temperature:=${TEMPERATURE}}"
  : "${alpha:=${ALPHA}}"
  : "${lr_s:=${LR_S}}"

  row_idx=$((row_idx + 1))
  start_kst="$(TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S')"

  echo
  echo "[sweep] === row ${row_idx}: ${run_name} ==="
  echo "[sweep]   ce=${lambda_ce}  cam=${lambda_cam}  pert=${lambda_pert}  d0=${d_zero}  tau=${tau_selce}"
  echo "[sweep]   T=${temperature}  alpha=${alpha}  lr_S=${lr_s}"

  ft_ts="${SWEEP_TS}_row$(printf '%02d' "${row_idx}")_${run_name}"

  set +e
  GEN_RUN_DIR="${GEN_RUN_DIR}" \
  RUN_TS_FT="${ft_ts}" \
  LAMBDA_CE="${lambda_ce}" \
  LAMBDA_CAM="${lambda_cam}" \
  LAMBDA_PERT="${lambda_pert}" \
  D_ZERO="${d_zero}" \
  TAU_SELCE="${tau_selce}" \
  TEMPERATURE="${temperature}" \
  ALPHA="${alpha}" \
  LR_S="${lr_s}" \
    bash "${SCRIPT_DIR}/run_cifar100_finetune.sh"
  status_code=$?
  set -e

  ft_dir="${SCRIPT_DIR}/runs/ft_${MODEL}_${ft_ts}"
  best_top1="NA"
  if [[ -f "${ft_dir}/best_top1.txt" ]]; then
    best_top1="$(cat "${ft_dir}/best_top1.txt")"
  fi

  status="OK"
  [[ ${status_code} -ne 0 ]] && status="FAIL(${status_code})"

  echo "${row_idx},${run_name},${start_kst},${status},${lambda_ce},${lambda_cam},${lambda_pert},${d_zero},${tau_selce},${temperature},${alpha},${lr_s},${best_top1},${ft_dir}" \
    >> "${RESULTS_CSV}"
  echo "[sweep] row ${row_idx} (${run_name}) done -> status=${status}  top1=${best_top1}"
done < "${GRID_FILE}"

echo
echo "[sweep] all rows done."
echo "[sweep] results: ${RESULTS_CSV}"
echo
echo "Leaderboard (top by best_top1):"
printf "  %-3s %-14s %-7s %-9s %-4s %-4s %-5s %-4s %-5s %-4s %-5s %-7s\n" \
  "rnk" "name" "top1" "status" "ce" "cam" "pert" "d0" "tau" "T" "alpha" "lr_S"
tail -n +2 "${RESULTS_CSV}" \
  | awk -F, '$13 != "NA"' \
  | sort -t, -k13,13gr \
  | awk -F, 'BEGIN{rnk=0} {rnk++; printf "  %-3d %-14s %-7s %-9s %-4s %-4s %-5s %-4s %-5s %-4s %-5s %-7s\n", rnk,$2,$13,$4,$5,$6,$7,$8,$9,$10,$11,$12}'
